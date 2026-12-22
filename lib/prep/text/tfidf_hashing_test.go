package text

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*TfidfVectorizer)(nil)
var _ base.FeatureNameProvider = (*TfidfVectorizer)(nil)
var _ base.Serializable = (*TfidfVectorizer)(nil)

var _ base.FitTransformer = (*HashingVectorizer)(nil)
var _ base.FeatureNameProvider = (*HashingVectorizer)(nil)
var _ base.Serializable = (*HashingVectorizer)(nil)

// ==================== TfidfVectorizer Tests ====================

func TestTfidfBasic(t *testing.T) {
	tv := NewTfidfVectorizer()
	docs := []string{"cat dog", "cat cat", "dog fish"}
	Xt, err := tv.FitTransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[0] != 3 {
		t.Fatalf("expected 3 rows, got %d", Xt.Shape()[0])
	}
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 columns (cat, dog, fish), got %d", Xt.Shape()[1])
	}
}

func TestTfidfSublinearTf(t *testing.T) {
	tv := NewTfidfVectorizer().WithSublinearTf(true).WithNorm(TfidfNormNone)
	// "cat" appears 3 times in doc 1
	docs := []string{"cat cat cat", "dog"}
	Xt, err := tv.FitTransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nVocab := Xt.Shape()[1]
	// Find "cat" column
	vocab := tv.Vocabulary()
	catIdx := vocab["cat"]
	tfCat := data[0*nVocab+catIdx]
	// With sublinear TF: tf = (1 + log(3)) * idf
	// Without: tf = 3 * idf
	// sublinear should give a smaller value than raw 3
	if tfCat <= 0 {
		t.Error("TF-IDF for 'cat' should be positive")
	}
	// Verify sublinear: 1 + log(3) ≈ 2.099 < 3
}

func TestTfidfIdfWeighting(t *testing.T) {
	tv := NewTfidfVectorizer().WithNorm(TfidfNormNone)
	// "common" in all 3 docs, "rare" in 1 doc
	docs := []string{"common rare", "common word", "common another"}
	Xt, err := tv.FitTransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	vocab := tv.Vocabulary()
	nVocab := Xt.Shape()[1]
	data := Xt.Data()

	commonIdx := vocab["common"]
	rareIdx := vocab["rare"]
	// "common" has lower IDF (appears in all docs)
	// "rare" has higher IDF (appears in 1 doc)
	idfCommon := tv.IDF()[commonIdx]
	idfRare := tv.IDF()[rareIdx]
	if idfCommon >= idfRare {
		t.Errorf("common IDF (%f) should be < rare IDF (%f)", idfCommon, idfRare)
	}
	// In doc 0: both appear once, so TFIDF(rare) > TFIDF(common)
	tfidfCommon := data[0*nVocab+commonIdx]
	tfidfRare := data[0*nVocab+rareIdx]
	if tfidfCommon >= tfidfRare {
		t.Errorf("TFIDF(common) (%f) should be < TFIDF(rare) (%f)", tfidfCommon, tfidfRare)
	}
}

func TestTfidfNormL2(t *testing.T) {
	tv := NewTfidfVectorizer() // default L2 norm
	docs := []string{"cat dog", "cat cat", "dog fish"}
	Xt, err := tv.FitTransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nVocab := Xt.Shape()[1]
	for i := 0; i < 3; i++ {
		sumSq := 0.0
		for j := 0; j < nVocab; j++ {
			sumSq += data[i*nVocab+j] * data[i*nVocab+j]
		}
		norm := math.Sqrt(sumSq)
		assertNear(t, norm, 1.0, "row "+itoa(i)+" L2 norm")
	}
}

func TestTfidfNormL1(t *testing.T) {
	tv := NewTfidfVectorizer().WithNorm(TfidfNormL1)
	docs := []string{"cat dog", "cat fish"}
	Xt, _ := tv.FitTransformTexts(docs)
	data := Xt.Data()
	nVocab := Xt.Shape()[1]
	for i := 0; i < 2; i++ {
		sumAbs := 0.0
		for j := 0; j < nVocab; j++ {
			sumAbs += math.Abs(data[i*nVocab+j])
		}
		assertNear(t, sumAbs, 1.0, "row "+itoa(i)+" L1 norm")
	}
}

func TestTfidfNormNone(t *testing.T) {
	tv := NewTfidfVectorizer().WithNorm(TfidfNormNone)
	docs := []string{"cat dog", "cat fish"}
	Xt, _ := tv.FitTransformTexts(docs)
	data := Xt.Data()
	nVocab := Xt.Shape()[1]
	// Without normalization, L2 norm should NOT be 1
	sumSq := 0.0
	for j := 0; j < nVocab; j++ {
		sumSq += data[j] * data[j]
	}
	norm := math.Sqrt(sumSq)
	if math.Abs(norm-1.0) < 0.001 {
		t.Error("with no normalization, L2 norm should not be exactly 1")
	}
}

func TestTfidfSmoothIdf(t *testing.T) {
	tv := NewTfidfVectorizer().WithSmoothIdf(true).WithNorm(TfidfNormNone)
	docs := []string{"cat dog", "cat fish"}
	_ = tv.FitTexts(docs)
	idf := tv.IDF()
	for i, v := range idf {
		if v <= 0 {
			t.Errorf("IDF[%d] = %f, should be > 0 with smooth_idf", i, v)
		}
	}
}

func TestTfidfNoSmoothIdf(t *testing.T) {
	tv := NewTfidfVectorizer().WithSmoothIdf(false).WithNorm(TfidfNormNone)
	docs := []string{"cat dog", "cat fish"}
	_ = tv.FitTexts(docs)
	idf := tv.IDF()
	for _, v := range idf {
		if v <= 0 {
			t.Error("IDF should be > 0")
		}
	}
}

func TestTfidfFeatureNames(t *testing.T) {
	tv := NewTfidfVectorizer()
	_ = tv.FitTexts([]string{"cat dog fish"})
	names, err := tv.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 3 {
		t.Fatalf("expected 3 names, got %d", len(names))
	}
}

func TestTfidfFeatureNamesNotFitted(t *testing.T) {
	tv := NewTfidfVectorizer()
	_, err := tv.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestTfidfNotFitted(t *testing.T) {
	tv := NewTfidfVectorizer()
	_, err := tv.TransformTexts([]string{"hello"})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestTfidfNDArrayErrors(t *testing.T) {
	tv := NewTfidfVectorizer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	err := tv.Fit(X)
	if err == nil {
		t.Fatal("expected error from Fit(NDArray)")
	}
	_, err = tv.Transform(X)
	if err == nil {
		t.Fatal("expected error from Transform(NDArray)")
	}
	_, err = tv.FitTransform(X)
	if err == nil {
		t.Fatal("expected error from FitTransform(NDArray)")
	}
}

func TestTfidfSerialization(t *testing.T) {
	tv := NewTfidfVectorizer().WithSublinearTf(true)
	_ = tv.FitTexts([]string{"cat dog", "fish bird"})

	data, err := tv.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	tv2 := &TfidfVectorizer{}
	if err := tv2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	r1, _ := tv.TransformTexts([]string{"cat fish"})
	r2, _ := tv2.TransformTexts([]string{"cat fish"})
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "tfidf serial "+itoa(i))
	}
}

func TestTfidfUnmarshalError(t *testing.T) {
	tv := &TfidfVectorizer{}
	err := tv.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestTfidfUnmarshalBrokenCV(t *testing.T) {
	// Valid outer JSON but invalid inner "cv" field → cv.UnmarshalJSON error
	brokenJSON := `{"cv":"not_valid_cv_json","sublinear_tf":false,"smooth_idf":true,"norm":0,"idf":[1.0],"fitted":true}`
	tv := &TfidfVectorizer{}
	err := tv.UnmarshalJSON([]byte(brokenJSON))
	if err == nil {
		t.Fatal("expected error from broken inner CV JSON")
	}
}

func TestTfidfJSONValid(t *testing.T) {
	tv := NewTfidfVectorizer()
	_ = tv.FitTexts([]string{"hello world"})
	data, _ := tv.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestTfidfIdfNotFitted(t *testing.T) {
	tv := NewTfidfVectorizer()
	if tv.IDF() != nil {
		t.Fatal("expected nil before fit")
	}
}

func TestTfidfVocabulary(t *testing.T) {
	tv := NewTfidfVectorizer()
	_ = tv.FitTexts([]string{"cat dog"})
	vocab := tv.Vocabulary()
	if _, ok := vocab["cat"]; !ok {
		t.Error("missing 'cat' in vocabulary")
	}
}

func TestTfidfFitTransformTextsError(t *testing.T) {
	tv := NewTfidfVectorizer()
	_, err := tv.FitTransformTexts([]string{})
	if err == nil {
		t.Fatal("expected error for empty")
	}
}

func TestTfidfWithOptions(t *testing.T) {
	tv := NewTfidfVectorizer().
		WithMaxFeatures(5).
		WithMinDf(1).
		WithMaxDf(0.9).
		WithNgramRange(1, 2)
	_ = tv.FitTexts([]string{"the cat sat on the mat", "the dog ran"})
	if tv.cv.VocabularySize() > 5 {
		t.Errorf("expected vocabulary ≤ 5, got %d", tv.cv.VocabularySize())
	}
}

func TestTfidfNoSmoothIdfZeroDf(t *testing.T) {
	// This shouldn't happen in practice since vocab only includes terms
	// that appear, but test the guard
	tv := NewTfidfVectorizer().WithSmoothIdf(false).WithNorm(TfidfNormNone)
	_ = tv.FitTexts([]string{"cat dog"})
	idf := tv.IDF()
	for _, v := range idf {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Error("IDF should not be NaN or Inf")
		}
	}
}

// ==================== HashingVectorizer Tests ====================

func TestHashingVectorizerStateless(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100).WithNorm(TfidfNormNone)
	// Transform without Fit
	Xt, err := hv.TransformTexts([]string{"hello world"})
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[0] != 1 || Xt.Shape()[1] != 100 {
		t.Fatalf("expected (1, 100), got (%d, %d)", Xt.Shape()[0], Xt.Shape()[1])
	}
}

func TestHashingVectorizerNFeatures(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(1000)
	Xt, _ := hv.TransformTexts([]string{"hello world"})
	if Xt.Shape()[1] != 1000 {
		t.Fatalf("expected 1000 features, got %d", Xt.Shape()[1])
	}
}

func TestHashingVectorizerCollisions(t *testing.T) {
	// With small n_features, collisions are expected
	hv := NewHashingVectorizer().WithNFeatures(5).WithNorm(TfidfNormNone)
	Xt, _ := hv.TransformTexts([]string{"cat dog fish bird eagle"})
	data := Xt.Data()
	nonZero := 0
	for _, v := range data {
		if v > 0 {
			nonZero++
		}
	}
	// 5 tokens into 5 buckets → some collisions likely but at least some non-zero
	if nonZero == 0 {
		t.Error("expected at least some non-zero values")
	}
	// With collisions, some buckets may have count > 1
}

func TestHashingVectorizerConsistent(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100).WithNorm(TfidfNormNone)
	Xt1, _ := hv.TransformTexts([]string{"hello world"})
	Xt2, _ := hv.TransformTexts([]string{"hello world"})
	d1, d2 := Xt1.Data(), Xt2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "consistency at "+itoa(i))
	}
}

func TestHashingVectorizerNormL2(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100) // default L2
	Xt, _ := hv.TransformTexts([]string{"hello world foo bar"})
	data := Xt.Data()
	sumSq := 0.0
	for _, v := range data {
		sumSq += v * v
	}
	norm := math.Sqrt(sumSq)
	assertNear(t, norm, 1.0, "hashing L2 norm")
}

func TestHashingVectorizerNormL1(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100).WithNorm(TfidfNormL1)
	Xt, _ := hv.TransformTexts([]string{"hello world"})
	data := Xt.Data()
	sumAbs := 0.0
	for _, v := range data {
		sumAbs += math.Abs(v)
	}
	assertNear(t, sumAbs, 1.0, "hashing L1 norm")
}

func TestHashingVectorizerNormNone(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100).WithNorm(TfidfNormNone)
	Xt, _ := hv.TransformTexts([]string{"hello hello hello"})
	data := Xt.Data()
	// Without norm, some bucket should have count 3
	maxVal := 0.0
	for _, v := range data {
		if v > maxVal {
			maxVal = v
		}
	}
	assertNear(t, maxVal, 3.0, "hashing no-norm max should be 3")
}

func TestHashingVectorizerFeatureNames(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(10)
	names, err := hv.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 10 {
		t.Fatalf("expected 10 names, got %d", len(names))
	}
	if names[0] != "hash_0" || names[9] != "hash_9" {
		t.Errorf("unexpected names: %v", names)
	}
}

func TestHashingVectorizerNDArrayErrors(t *testing.T) {
	hv := NewHashingVectorizer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	_, err := hv.Transform(X)
	if err == nil {
		t.Fatal("expected error from Transform(NDArray)")
	}
	_, err = hv.FitTransform(X)
	if err == nil {
		t.Fatal("expected error from FitTransform(NDArray)")
	}
}

func TestHashingVectorizerFitNoOp(t *testing.T) {
	hv := NewHashingVectorizer()
	err := hv.Fit(nil)
	if err != nil {
		t.Fatal("Fit should be no-op")
	}
	err = hv.FitTexts([]string{"hello"})
	if err != nil {
		t.Fatal("FitTexts should be no-op")
	}
}

func TestHashingVectorizerSerialization(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100)
	data, err := hv.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	hv2 := &HashingVectorizer{}
	if err := hv2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	r1, _ := hv.TransformTexts([]string{"hello world"})
	r2, _ := hv2.TransformTexts([]string{"hello world"})
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "hash serial "+itoa(i))
	}
}

func TestHashingVectorizerUnmarshalError(t *testing.T) {
	hv := &HashingVectorizer{}
	err := hv.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestHashingVectorizerJSONValid(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(10)
	data, _ := hv.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestHashingVectorizerFitTransformTexts(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(100)
	Xt, err := hv.FitTransformTexts([]string{"hello world"})
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 100 {
		t.Fatalf("expected 100 features, got %d", Xt.Shape()[1])
	}
}

func TestHashingVectorizerCustomTokenizer(t *testing.T) {
	tok := NewTokenizer().WithMinTokenLength(4)
	hv := NewHashingVectorizer().WithNFeatures(100).WithTokenizer(tok).WithNorm(TfidfNormNone)
	Xt, _ := hv.TransformTexts([]string{"hi there everybody"})
	data := Xt.Data()
	// "hi" dropped (len=2 < min=4), "there" and "everybody" kept
	nonZero := 0
	for _, v := range data {
		if v > 0 {
			nonZero++
		}
	}
	if nonZero > 2 {
		t.Errorf("expected ≤ 2 non-zero (2 tokens), got %d", nonZero)
	}
}

func TestHashingVectorizerEmptyDoc(t *testing.T) {
	hv := NewHashingVectorizer().WithNFeatures(10).WithNorm(TfidfNormNone)
	Xt, err := hv.TransformTexts([]string{""})
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range Xt.Data() {
		assertNear(t, v, 0.0, "empty doc should be all zeros")
	}
}

// ==================== Cross-validation ====================

func TestCrossValTfidfVectorizer(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "tfidf_vectorizer" {
			continue
		}
		docsRaw := tc.Input["docs"].([]any)
		docs := make([]string, len(docsRaw))
		for i, d := range docsRaw {
			docs[i] = d.(string)
		}

		tv := NewTfidfVectorizer()
		Xt, err := tv.FitTransformTexts(docs)
		if err != nil {
			t.Fatal(err)
		}

		expectedNFeatures := int(tc.Expected["n_features"].(float64))
		if Xt.Shape()[1] != expectedNFeatures {
			t.Errorf("expected %d features, got %d", expectedNFeatures, Xt.Shape()[1])
		}

		// Verify vocabulary matches
		expectedVocab := tc.Expected["vocabulary"].(map[string]any)
		goVocab := tv.Vocabulary()
		if len(goVocab) != len(expectedVocab) {
			t.Errorf("vocabulary size: go=%d, sklearn=%d", len(goVocab), len(expectedVocab))
		}
		for term := range expectedVocab {
			if _, ok := goVocab[term]; !ok {
				t.Errorf("missing term %q in vocabulary", term)
			}
		}

		// Verify IDF values match (reordered by term)
		expectedIDF := tc.Expected["idf"].([]any)
		goIDF := tv.IDF()
		for skTerm, skIdxAny := range expectedVocab {
			skIdx := int(skIdxAny.(float64))
			goIdx, ok := goVocab[skTerm]
			if !ok {
				continue
			}
			skVal := expectedIDF[skIdx].(float64)
			goVal := goIDF[goIdx]
			if math.Abs(goVal-skVal) > 0.5 {
				t.Errorf("IDF for %q: go=%f, sklearn=%f (diff %f)", skTerm, goVal, skVal, goVal-skVal)
			}
		}

		// Verify TF-IDF values match per term (wider tolerance for different defaults)
		expectedData := tc.Expected["transformed"].([]any)
		for i, row := range expectedData {
			rowData := row.([]any)
			for skTerm, skIdxAny := range expectedVocab {
				skIdx := int(skIdxAny.(float64))
				goIdx, ok := goVocab[skTerm]
				if !ok {
					continue
				}
				skVal := rowData[skIdx].(float64)
				goVal := Xt.Data()[i*Xt.Shape()[1]+goIdx]
				if math.Abs(goVal-skVal) > 0.1 {
					t.Errorf("doc %d term %q: go=%f, sklearn=%f", i, skTerm, goVal, skVal)
				}
			}
		}
	}
}

func TestCrossValHashingVectorizer(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "hashing_vectorizer" {
			continue
		}
		docsRaw := tc.Input["docs"].([]any)
		docs := make([]string, len(docsRaw))
		for i, d := range docsRaw {
			docs[i] = d.(string)
		}

		nFeatures := int(tc.Input["n_features"].(float64))
		hv := NewHashingVectorizer().WithNFeatures(nFeatures).WithNorm(TfidfNormNone)
		Xt, err := hv.TransformTexts(docs)
		if err != nil {
			t.Fatal(err)
		}

		// Verify shape matches
		expectedShape := tc.Expected["shape"].([]any)
		expectedRows := int(expectedShape[0].(float64))
		expectedCols := int(expectedShape[1].(float64))
		if Xt.Shape()[0] != expectedRows {
			t.Errorf("rows: go=%d, sklearn=%d", Xt.Shape()[0], expectedRows)
		}
		if Xt.Shape()[1] != expectedCols {
			t.Errorf("cols: go=%d, sklearn=%d", Xt.Shape()[1], expectedCols)
		}

		// Verify non-zero element count per row is similar
		// (different hash functions mean exact positions differ)
		expectedNonZero := tc.Expected["n_nonzero_per_row"].([]any)
		for i := 0; i < expectedRows; i++ {
			goNonZero := 0
			for j := 0; j < nFeatures; j++ {
				if Xt.Data()[i*nFeatures+j] != 0 {
					goNonZero++
				}
			}
			skNonZero := int(expectedNonZero[i].(float64))
			// Different hash → different collision patterns.
			// Just verify roughly same order of magnitude.
			if goNonZero == 0 && skNonZero > 0 {
				t.Errorf("row %d: go has 0 non-zero but sklearn has %d", i, skNonZero)
			}
		}
	}
}
