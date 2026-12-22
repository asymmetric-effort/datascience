package text

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// TfidfNorm defines the row normalization for TF-IDF output.
type TfidfNorm int

const (
	// TfidfNormL2 normalizes rows to unit L2 norm (default).
	TfidfNormL2 TfidfNorm = iota
	// TfidfNormL1 normalizes rows to unit L1 norm.
	TfidfNormL1
	// TfidfNormNone applies no row normalization.
	TfidfNormNone
)

// TfidfVectorizer converts text documents to a TF-IDF weighted matrix.
// It combines CountVectorizer's vocabulary learning with TF-IDF weighting.
type TfidfVectorizer struct {
	cv          *CountVectorizer
	sublinearTf bool
	smoothIdf   bool
	norm        TfidfNorm
	idf         []float64 // inverse document frequency per term
	fitted      bool
}

// NewTfidfVectorizer creates a new TfidfVectorizer with defaults.
func NewTfidfVectorizer() *TfidfVectorizer {
	return &TfidfVectorizer{
		cv:        NewCountVectorizer(),
		smoothIdf: true,
		norm:      TfidfNormL2,
	}
}

// WithSublinearTf sets whether to apply sublinear TF scaling: tf = 1 + log(tf).
func (v *TfidfVectorizer) WithSublinearTf(b bool) *TfidfVectorizer {
	v.sublinearTf = b
	return v
}

// WithSmoothIdf sets whether to smooth IDF: log((1+n) / (1+df)) + 1.
func (v *TfidfVectorizer) WithSmoothIdf(b bool) *TfidfVectorizer {
	v.smoothIdf = b
	return v
}

// WithNorm sets the row normalization method.
func (v *TfidfVectorizer) WithNorm(n TfidfNorm) *TfidfVectorizer {
	v.norm = n
	return v
}

// WithMaxFeatures delegates to the internal CountVectorizer.
func (v *TfidfVectorizer) WithMaxFeatures(n int) *TfidfVectorizer {
	v.cv.WithMaxFeatures(n)
	return v
}

// WithMinDf delegates to the internal CountVectorizer.
func (v *TfidfVectorizer) WithMinDf(n int) *TfidfVectorizer {
	v.cv.WithMinDf(n)
	return v
}

// WithMaxDf delegates to the internal CountVectorizer.
func (v *TfidfVectorizer) WithMaxDf(frac float64) *TfidfVectorizer {
	v.cv.WithMaxDf(frac)
	return v
}

// WithNgramRange delegates to the internal CountVectorizer.
func (v *TfidfVectorizer) WithNgramRange(min, max int) *TfidfVectorizer {
	v.cv.WithNgramRange(min, max)
	return v
}

// Fit satisfies FitTransformer but requires text input.
func (v *TfidfVectorizer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	return base.ErrInvalidInput("TfidfVectorizer.Fit requires text input; use FitTexts instead")
}

// FitTexts builds vocabulary and computes IDF from documents.
func (v *TfidfVectorizer) FitTexts(docs []string) error {
	if err := v.cv.FitTexts(docs); err != nil {
		return err
	}

	nDocs := len(docs)
	nVocab := v.cv.VocabularySize()
	v.idf = make([]float64, nVocab)

	// Count document frequency per term
	df := make([]float64, nVocab)
	for _, doc := range docs {
		tokens := v.cv.tokenizer.Tokenize(doc)
		ngrams := v.cv.generateNgrams(tokens)
		seen := make(map[int]bool)
		for _, gram := range ngrams {
			if idx, ok := v.cv.vocabulary[gram]; ok && !seen[idx] {
				df[idx]++
				seen[idx] = true
			}
		}
	}

	// Compute IDF
	for i := 0; i < nVocab; i++ {
		if v.smoothIdf {
			v.idf[i] = math.Log(float64(1+nDocs)/float64(1+int(df[i]))) + 1
		} else {
			if df[i] == 0 {
				v.idf[i] = 0 // defensive: vocab only includes terms that appear, so df >= 1
			} else {
				v.idf[i] = math.Log(float64(nDocs)/df[i]) + 1
			}
		}
	}

	v.fitted = true
	return nil
}

// Transform satisfies FitTransformer but requires text input.
func (v *TfidfVectorizer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	return nil, base.ErrInvalidInput("TfidfVectorizer.Transform requires text input; use TransformTexts instead")
}

// TransformTexts converts documents to TF-IDF weighted matrix.
func (v *TfidfVectorizer) TransformTexts(docs []string) (*numgo.NDArray, error) {
	if !v.fitted {
		return nil, base.ErrNotFitted("TfidfVectorizer")
	}

	countMatrix, err := v.cv.TransformTexts(docs)
	if err != nil { // defensive: cv is always fitted after FitTexts
		return nil, err
	}

	nDocs := countMatrix.Shape()[0]
	nVocab := countMatrix.Shape()[1]
	data := countMatrix.Data()
	out := make([]float64, len(data))

	for i := 0; i < nDocs; i++ {
		for j := 0; j < nVocab; j++ {
			tf := data[i*nVocab+j]
			if v.sublinearTf && tf > 0 {
				tf = 1 + math.Log(tf)
			}
			out[i*nVocab+j] = tf * v.idf[j]
		}

		// Row normalization
		switch v.norm {
		case TfidfNormL2:
			sumSq := 0.0
			for j := 0; j < nVocab; j++ {
				sumSq += out[i*nVocab+j] * out[i*nVocab+j]
			}
			norm := math.Sqrt(sumSq)
			if norm > 0 {
				for j := 0; j < nVocab; j++ {
					out[i*nVocab+j] /= norm
				}
			}
		case TfidfNormL1:
			sumAbs := 0.0
			for j := 0; j < nVocab; j++ {
				sumAbs += math.Abs(out[i*nVocab+j])
			}
			if sumAbs > 0 {
				for j := 0; j < nVocab; j++ {
					out[i*nVocab+j] /= sumAbs
				}
			}
		} // TfidfNormNone: no normalization
	}

	return numgo.NewNDArray([]int{nDocs, nVocab}, out), nil
}

// FitTransformTexts fits and transforms in one step.
func (v *TfidfVectorizer) FitTransformTexts(docs []string) (*numgo.NDArray, error) {
	if err := v.FitTexts(docs); err != nil {
		return nil, err
	}
	return v.TransformTexts(docs)
}

// FitTransform satisfies FitTransformer but requires text input.
func (v *TfidfVectorizer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	return nil, base.ErrInvalidInput("TfidfVectorizer.FitTransform requires text; use FitTransformTexts")
}

// IDF returns the learned IDF values per term.
func (v *TfidfVectorizer) IDF() []float64 {
	if !v.fitted {
		return nil
	}
	out := make([]float64, len(v.idf))
	copy(out, v.idf)
	return out
}

// Vocabulary delegates to the internal CountVectorizer.
func (v *TfidfVectorizer) Vocabulary() map[string]int {
	return v.cv.Vocabulary()
}

// FeatureNamesOut delegates to the internal CountVectorizer.
func (v *TfidfVectorizer) FeatureNamesOut() ([]string, error) {
	if !v.fitted {
		return nil, base.ErrNotFitted("TfidfVectorizer")
	}
	return v.cv.FeatureNamesOut()
}

type tfidfVectorizerJSON struct {
	CV          json.RawMessage `json:"cv"`
	SublinearTf bool            `json:"sublinear_tf"`
	SmoothIdf   bool            `json:"smooth_idf"`
	Norm        TfidfNorm       `json:"norm"`
	IDF         []float64       `json:"idf"`
	Fitted      bool            `json:"fitted"`
}

func (v *TfidfVectorizer) MarshalJSON() ([]byte, error) {
	cvData, err := v.cv.MarshalJSON()
	if err != nil {
		return nil, err // defensive: cv.MarshalJSON on a valid struct cannot fail
	}
	return json.Marshal(tfidfVectorizerJSON{
		CV: cvData, SublinearTf: v.sublinearTf, SmoothIdf: v.smoothIdf,
		Norm: v.norm, IDF: v.idf, Fitted: v.fitted,
	})
}

func (v *TfidfVectorizer) UnmarshalJSON(data []byte) error {
	var val tfidfVectorizerJSON
	if err := json.Unmarshal(data, &val); err != nil {
		return err
	}
	v.cv = &CountVectorizer{}
	if err := v.cv.UnmarshalJSON(val.CV); err != nil {
		return err
	}
	v.sublinearTf = val.SublinearTf
	v.smoothIdf = val.SmoothIdf
	v.norm = val.Norm
	v.idf = val.IDF
	v.fitted = val.Fitted
	return nil
}
