package text

import (
	"encoding/json"
	"sort"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// CountVectorizer converts a collection of text documents to a matrix of
// token counts (bag-of-words representation).
//
// During Fit, it builds a vocabulary from the corpus. During Transform,
// each document is represented as a count vector over the vocabulary.
type CountVectorizer struct {
	tokenizer   *Tokenizer
	maxFeatures int            // max vocabulary size (0 = unlimited)
	minDf       int            // min document frequency (absolute count)
	maxDfFrac   float64        // max document frequency as fraction of total docs (1.0 = no limit)
	ngramMin    int            // minimum ngram size (1 = unigram)
	ngramMax    int            // maximum ngram size (1 = unigram only)
	vocabulary  map[string]int // token → column index
	vocabList   []string       // ordered vocabulary (for column names)
	fitted      bool
}

// NewCountVectorizer creates a new CountVectorizer with default options.
func NewCountVectorizer() *CountVectorizer {
	return &CountVectorizer{
		tokenizer: NewTokenizer(),
		maxDfFrac: 1.0,
		ngramMin:  1,
		ngramMax:  1,
	}
}

// WithTokenizer sets a custom tokenizer.
func (v *CountVectorizer) WithTokenizer(t *Tokenizer) *CountVectorizer {
	v.tokenizer = t
	return v
}

// WithMaxFeatures sets the maximum vocabulary size.
func (v *CountVectorizer) WithMaxFeatures(n int) *CountVectorizer {
	v.maxFeatures = n
	return v
}

// WithMinDf sets the minimum document frequency (absolute count).
func (v *CountVectorizer) WithMinDf(n int) *CountVectorizer {
	v.minDf = n
	return v
}

// WithMaxDf sets the maximum document frequency as a fraction of total documents.
func (v *CountVectorizer) WithMaxDf(frac float64) *CountVectorizer {
	v.maxDfFrac = frac
	return v
}

// WithNgramRange sets the ngram range [min, max].
func (v *CountVectorizer) WithNgramRange(min, max int) *CountVectorizer {
	v.ngramMin = min
	v.ngramMax = max
	return v
}

// Fit builds the vocabulary from a corpus of text documents.
func (v *CountVectorizer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	return base.ErrInvalidInput("CountVectorizer.Fit requires text input; use FitTexts instead")
}

// FitTexts builds the vocabulary from text documents.
func (v *CountVectorizer) FitTexts(docs []string) error {
	if len(docs) == 0 {
		return base.ErrInvalidInput("CountVectorizer requires at least one document")
	}

	nDocs := len(docs)
	tokenizedDocs := make([][]string, nDocs)
	for i, doc := range docs {
		tokens := v.tokenizer.Tokenize(doc)
		tokenizedDocs[i] = v.generateNgrams(tokens)
	}

	// Count document frequency per token
	df := make(map[string]int)
	for _, tokens := range tokenizedDocs {
		seen := make(map[string]bool)
		for _, t := range tokens {
			if !seen[t] {
				df[t]++
				seen[t] = true
			}
		}
	}

	// Count total frequency for vocabulary selection
	tf := make(map[string]int)
	for _, tokens := range tokenizedDocs {
		for _, t := range tokens {
			tf[t]++
		}
	}

	// Filter by min_df and max_df
	maxDfCount := int(v.maxDfFrac * float64(nDocs))
	if maxDfCount < 1 {
		maxDfCount = 1
	}

	type termFreq struct {
		term  string
		count int
	}
	var candidates []termFreq
	for term, docFreq := range df {
		if v.minDf > 0 && docFreq < v.minDf {
			continue
		}
		if v.maxDfFrac < 1.0 && docFreq > maxDfCount {
			continue
		}
		candidates = append(candidates, termFreq{term, tf[term]})
	}

	// Sort by frequency descending, then alphabetically for ties
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].count != candidates[j].count {
			return candidates[i].count > candidates[j].count
		}
		return candidates[i].term < candidates[j].term
	})

	// Apply max_features
	if v.maxFeatures > 0 && len(candidates) > v.maxFeatures {
		candidates = candidates[:v.maxFeatures]
	}

	// Sort alphabetically for deterministic column order
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].term < candidates[j].term
	})

	v.vocabulary = make(map[string]int, len(candidates))
	v.vocabList = make([]string, len(candidates))
	for i, c := range candidates {
		v.vocabulary[c.term] = i
		v.vocabList[i] = c.term
	}

	v.fitted = true
	return nil
}

// generateNgrams generates all ngrams in the configured range from tokens.
func (v *CountVectorizer) generateNgrams(tokens []string) []string {
	if v.ngramMin == 1 && v.ngramMax == 1 {
		return tokens
	}

	var ngrams []string
	for n := v.ngramMin; n <= v.ngramMax; n++ {
		for i := 0; i <= len(tokens)-n; i++ {
			gram := tokens[i]
			for j := 1; j < n; j++ {
				gram += " " + tokens[i+j]
			}
			ngrams = append(ngrams, gram)
		}
	}
	return ngrams
}

// Transform converts documents to count vectors.
func (v *CountVectorizer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	return nil, base.ErrInvalidInput("CountVectorizer.Transform requires text input; use TransformTexts instead")
}

// TransformTexts converts text documents to a count matrix.
func (v *CountVectorizer) TransformTexts(docs []string) (*numgo.NDArray, error) {
	if !v.fitted {
		return nil, base.ErrNotFitted("CountVectorizer")
	}

	nDocs := len(docs)
	nVocab := len(v.vocabList)
	out := make([]float64, nDocs*nVocab)

	for i, doc := range docs {
		tokens := v.tokenizer.Tokenize(doc)
		ngrams := v.generateNgrams(tokens)
		for _, gram := range ngrams {
			if idx, ok := v.vocabulary[gram]; ok {
				out[i*nVocab+idx]++
			}
		}
	}

	return numgo.NewNDArray([]int{nDocs, nVocab}, out), nil
}

// FitTransformTexts fits and transforms in one step.
func (v *CountVectorizer) FitTransformTexts(docs []string) (*numgo.NDArray, error) {
	if err := v.FitTexts(docs); err != nil {
		return nil, err
	}
	return v.TransformTexts(docs)
}

// FitTransform satisfies the FitTransformer interface but requires text input.
func (v *CountVectorizer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	return nil, base.ErrInvalidInput("CountVectorizer.FitTransform requires text input; use FitTransformTexts instead")
}

// Vocabulary returns the learned token→index mapping.
func (v *CountVectorizer) Vocabulary() map[string]int {
	if !v.fitted {
		return nil
	}
	out := make(map[string]int, len(v.vocabulary))
	for k, val := range v.vocabulary {
		out[k] = val
	}
	return out
}

// VocabularySize returns the number of terms in the vocabulary.
func (v *CountVectorizer) VocabularySize() int {
	return len(v.vocabList)
}

// FeatureNamesOut returns the vocabulary terms in column order.
func (v *CountVectorizer) FeatureNamesOut() ([]string, error) {
	if !v.fitted {
		return nil, base.ErrNotFitted("CountVectorizer")
	}
	out := make([]string, len(v.vocabList))
	copy(out, v.vocabList)
	return out, nil
}

type countVectorizerJSON struct {
	MaxFeatures int            `json:"max_features"`
	MinDf       int            `json:"min_df"`
	MaxDfFrac   float64        `json:"max_df_frac"`
	NgramMin    int            `json:"ngram_min"`
	NgramMax    int            `json:"ngram_max"`
	Vocabulary  map[string]int `json:"vocabulary"`
	VocabList   []string       `json:"vocab_list"`
	Fitted      bool           `json:"fitted"`
}

// MarshalJSON serializes the fitted vectorizer.
func (v *CountVectorizer) MarshalJSON() ([]byte, error) {
	return json.Marshal(countVectorizerJSON{
		MaxFeatures: v.maxFeatures,
		MinDf:       v.minDf,
		MaxDfFrac:   v.maxDfFrac,
		NgramMin:    v.ngramMin,
		NgramMax:    v.ngramMax,
		Vocabulary:  v.vocabulary,
		VocabList:   v.vocabList,
		Fitted:      v.fitted,
	})
}

// UnmarshalJSON restores a fitted vectorizer.
func (v *CountVectorizer) UnmarshalJSON(data []byte) error {
	var val countVectorizerJSON
	if err := json.Unmarshal(data, &val); err != nil {
		return err
	}
	v.maxFeatures = val.MaxFeatures
	v.minDf = val.MinDf
	v.maxDfFrac = val.MaxDfFrac
	v.ngramMin = val.NgramMin
	v.ngramMax = val.NgramMax
	v.vocabulary = val.Vocabulary
	v.vocabList = val.VocabList
	v.fitted = val.Fitted
	if v.tokenizer == nil {
		v.tokenizer = NewTokenizer()
	}
	return nil
}

// itoa converts int to string without importing strconv in every file.
func itoa(n int) string {
	return strconv.Itoa(n)
}
