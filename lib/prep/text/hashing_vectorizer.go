package text

import (
	"encoding/json"
	"hash/fnv"
	"math"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// HashingVectorizer converts text documents to a fixed-size feature matrix
// using the hashing trick. It is stateless — no Fit needed, no vocabulary stored.
//
// Tokens are hashed to indices in [0, n_features). Different tokens may
// collide (map to the same index). No InverseTransform is possible since
// the hash is not invertible.
type HashingVectorizer struct {
	tokenizer *Tokenizer
	nFeatures int
	norm      TfidfNorm // row normalization
}

// NewHashingVectorizer creates a new HashingVectorizer with 2^20 features.
func NewHashingVectorizer() *HashingVectorizer {
	return &HashingVectorizer{
		tokenizer: NewTokenizer(),
		nFeatures: 1 << 20, // 1,048,576
		norm:      TfidfNormL2,
	}
}

// WithNFeatures sets the number of output features.
func (h *HashingVectorizer) WithNFeatures(n int) *HashingVectorizer {
	h.nFeatures = n
	return h
}

// WithNorm sets the row normalization.
func (h *HashingVectorizer) WithNorm(n TfidfNorm) *HashingVectorizer {
	h.norm = n
	return h
}

// WithTokenizer sets a custom tokenizer.
func (h *HashingVectorizer) WithTokenizer(t *Tokenizer) *HashingVectorizer {
	h.tokenizer = t
	return h
}

// hashToken maps a token to an index in [0, n_features) using FNV-1a.
func (h *HashingVectorizer) hashToken(token string) int {
	hasher := fnv.New32a()
	hasher.Write([]byte(token))
	return int(hasher.Sum32()) % h.nFeatures
}

// Fit is a no-op — HashingVectorizer is stateless.
func (h *HashingVectorizer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	return nil
}

// FitTexts is a no-op — stateless.
func (h *HashingVectorizer) FitTexts(docs []string) error {
	return nil
}

// Transform satisfies FitTransformer but requires text input.
func (h *HashingVectorizer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	return nil, base.ErrInvalidInput("HashingVectorizer.Transform requires text; use TransformTexts")
}

// TransformTexts converts documents to a hashed feature matrix.
func (h *HashingVectorizer) TransformTexts(docs []string) (*numgo.NDArray, error) {
	nDocs := len(docs)
	out := make([]float64, nDocs*h.nFeatures)

	for i, doc := range docs {
		tokens := h.tokenizer.Tokenize(doc)
		for _, token := range tokens {
			idx := h.hashToken(token)
			out[i*h.nFeatures+idx]++
		}

		// Row normalization
		switch h.norm {
		case TfidfNormL2:
			sumSq := 0.0
			for j := 0; j < h.nFeatures; j++ {
				sumSq += out[i*h.nFeatures+j] * out[i*h.nFeatures+j]
			}
			norm := math.Sqrt(sumSq)
			if norm > 0 {
				for j := 0; j < h.nFeatures; j++ {
					out[i*h.nFeatures+j] /= norm
				}
			}
		case TfidfNormL1:
			sumAbs := 0.0
			for j := 0; j < h.nFeatures; j++ {
				sumAbs += math.Abs(out[i*h.nFeatures+j])
			}
			if sumAbs > 0 {
				for j := 0; j < h.nFeatures; j++ {
					out[i*h.nFeatures+j] /= sumAbs
				}
			}
		}
	}

	return numgo.NewNDArray([]int{nDocs, h.nFeatures}, out), nil
}

// FitTransform is equivalent to Transform (stateless).
func (h *HashingVectorizer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	return nil, base.ErrInvalidInput("HashingVectorizer.FitTransform requires text; use TransformTexts")
}

// FitTransformTexts is equivalent to TransformTexts (stateless).
func (h *HashingVectorizer) FitTransformTexts(docs []string) (*numgo.NDArray, error) {
	return h.TransformTexts(docs)
}

// FeatureNamesOut returns generic feature names (hash_0, hash_1, ...).
func (h *HashingVectorizer) FeatureNamesOut() ([]string, error) {
	names := make([]string, h.nFeatures)
	for i := range names {
		names[i] = "hash_" + strconv.Itoa(i)
	}
	return names, nil
}

type hashingVectorizerJSON struct {
	NFeatures int       `json:"n_features"`
	Norm      TfidfNorm `json:"norm"`
}

func (h *HashingVectorizer) MarshalJSON() ([]byte, error) {
	return json.Marshal(hashingVectorizerJSON{
		NFeatures: h.nFeatures, Norm: h.norm,
	})
}

func (h *HashingVectorizer) UnmarshalJSON(data []byte) error {
	var val hashingVectorizerJSON
	if err := json.Unmarshal(data, &val); err != nil {
		return err
	}
	h.nFeatures = val.NFeatures
	h.norm = val.Norm
	if h.tokenizer == nil {
		h.tokenizer = NewTokenizer()
	}
	return nil
}
