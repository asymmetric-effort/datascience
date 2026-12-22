package text

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

const tol = 1e-10

func assertNear(t *testing.T, got, want float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %f, want %f", msg, got, want)
	}
}

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*CountVectorizer)(nil)
var _ base.FeatureNameProvider = (*CountVectorizer)(nil)
var _ base.Serializable = (*CountVectorizer)(nil)

// ==================== Tokenizer Tests ====================

func TestTokenizerWhitespace(t *testing.T) {
	tok := NewTokenizer().WithLowercase(false)
	tokens := tok.Tokenize("hello world")
	if len(tokens) != 2 || tokens[0] != "hello" || tokens[1] != "world" {
		t.Errorf("expected [hello, world], got %v", tokens)
	}
}

func TestTokenizerLowercase(t *testing.T) {
	tok := NewTokenizer()
	tokens := tok.Tokenize("Hello World")
	if len(tokens) != 2 || tokens[0] != "hello" || tokens[1] != "world" {
		t.Errorf("expected [hello, world], got %v", tokens)
	}
}

func TestTokenizerMinLength(t *testing.T) {
	tok := NewTokenizer().WithMinTokenLength(3)
	tokens := tok.Tokenize("I am here")
	if len(tokens) != 1 || tokens[0] != "here" {
		t.Errorf("expected [here], got %v", tokens)
	}
}

func TestTokenizerMaxLength(t *testing.T) {
	tok := NewTokenizer().WithMaxTokenLength(5)
	tokens := tok.Tokenize("hi there everybody")
	// "everybody" (9 chars) dropped
	if len(tokens) != 2 || tokens[0] != "hi" || tokens[1] != "there" {
		t.Errorf("expected [hi, there], got %v", tokens)
	}
}

func TestTokenizerStopwords(t *testing.T) {
	tok := NewTokenizer().WithStopwords(EnglishStopwords())
	tokens := tok.Tokenize("the cat is on the mat")
	// "the", "is", "on" are stopwords → removed
	for _, token := range tokens {
		if token == "the" || token == "is" || token == "on" {
			t.Errorf("stopword not removed: %s", token)
		}
	}
	if len(tokens) != 2 || tokens[0] != "cat" || tokens[1] != "mat" {
		t.Errorf("expected [cat, mat], got %v", tokens)
	}
}

func TestTokenizerRegex(t *testing.T) {
	tok := NewTokenizer().WithPattern(`\w+`).WithLowercase(false)
	tokens := tok.Tokenize("hello, world! foo-bar")
	// \w+ matches word characters: hello, world, foo, bar
	if len(tokens) != 4 {
		t.Errorf("expected 4 tokens, got %d: %v", len(tokens), tokens)
	}
}

func TestTokenizerEmptyString(t *testing.T) {
	tok := NewTokenizer()
	tokens := tok.Tokenize("")
	if len(tokens) != 0 {
		t.Errorf("expected empty tokens, got %v", tokens)
	}
}

func TestTokenizerWhitespaceOnly(t *testing.T) {
	tok := NewTokenizer()
	tokens := tok.Tokenize("   \t\n  ")
	if len(tokens) != 0 {
		t.Errorf("expected empty tokens, got %v", tokens)
	}
}

func TestTokenizerUnicode(t *testing.T) {
	tok := NewTokenizer()
	tokens := tok.Tokenize("你好 世界 🎉")
	if len(tokens) != 3 {
		t.Errorf("expected 3 unicode tokens, got %d: %v", len(tokens), tokens)
	}
}

func TestTokenizerTokenizeAll(t *testing.T) {
	tok := NewTokenizer()
	docs := []string{"hello world", "foo bar baz"}
	result := tok.TokenizeAll(docs)
	if len(result) != 2 || len(result[0]) != 2 || len(result[1]) != 3 {
		t.Errorf("unexpected result: %v", result)
	}
}

func TestEnglishStopwords(t *testing.T) {
	sw := EnglishStopwords()
	if len(sw) < 50 {
		t.Fatalf("expected at least 50 stopwords, got %d", len(sw))
	}
	// Check a few known stopwords
	swSet := make(map[string]bool)
	for _, w := range sw {
		swSet[w] = true
	}
	for _, w := range []string{"the", "is", "and", "in", "to"} {
		if !swSet[w] {
			t.Errorf("missing expected stopword: %s", w)
		}
	}
}

// ==================== CountVectorizer Tests ====================

func TestCountVectorizerFit(t *testing.T) {
	cv := NewCountVectorizer()
	docs := []string{"the cat sat", "the dog ran", "a cat ran"}
	err := cv.FitTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	vocab := cv.Vocabulary()
	if len(vocab) == 0 {
		t.Fatal("vocabulary should not be empty")
	}
	// Should contain "cat", "sat", "dog", "ran", "the", "a"
	if _, ok := vocab["cat"]; !ok {
		t.Error("vocabulary should contain 'cat'")
	}
}

func TestCountVectorizerTransform(t *testing.T) {
	cv := NewCountVectorizer()
	docs := []string{"cat dog", "cat cat", "dog dog dog"}
	_ = cv.FitTexts(docs)
	Xt, err := cv.TransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	// 3 docs × 2 vocab terms (cat, dog)
	if Xt.Shape()[0] != 3 || Xt.Shape()[1] != 2 {
		t.Fatalf("expected (3, 2), got (%d, %d)", Xt.Shape()[0], Xt.Shape()[1])
	}
	data := Xt.Data()
	// Vocab is sorted: cat=0, dog=1
	assertNear(t, data[0], 1.0, "doc0 cat count")
	assertNear(t, data[1], 1.0, "doc0 dog count")
	assertNear(t, data[2], 2.0, "doc1 cat count")
	assertNear(t, data[3], 0.0, "doc1 dog count")
	assertNear(t, data[4], 0.0, "doc2 cat count")
	assertNear(t, data[5], 3.0, "doc2 dog count")
}

func TestCountVectorizerMaxFeatures(t *testing.T) {
	cv := NewCountVectorizer().WithMaxFeatures(2)
	docs := []string{"a b c d e", "a b c", "a b"}
	_ = cv.FitTexts(docs)
	if cv.VocabularySize() > 2 {
		t.Errorf("expected vocabulary ≤ 2, got %d", cv.VocabularySize())
	}
}

func TestCountVectorizerMinDf(t *testing.T) {
	cv := NewCountVectorizer().WithMinDf(2)
	docs := []string{"cat dog", "cat bird", "dog fish"}
	_ = cv.FitTexts(docs)
	vocab := cv.Vocabulary()
	// "cat" appears in 2 docs, "dog" in 2 docs → kept
	// "bird" in 1 doc, "fish" in 1 doc → removed
	if _, ok := vocab["bird"]; ok {
		t.Error("'bird' should be removed (df=1 < min_df=2)")
	}
	if _, ok := vocab["cat"]; !ok {
		t.Error("'cat' should be kept (df=2 >= min_df=2)")
	}
}

func TestCountVectorizerMaxDf(t *testing.T) {
	cv := NewCountVectorizer().WithMaxDf(0.5)
	docs := []string{"cat dog", "cat bird", "cat fish", "dog fish"}
	_ = cv.FitTexts(docs)
	vocab := cv.Vocabulary()
	// "cat" appears in 3/4=0.75 docs → removed (> max_df=0.5)
	if _, ok := vocab["cat"]; ok {
		t.Error("'cat' should be removed (df=0.75 > max_df=0.5)")
	}
}

func TestCountVectorizerBigrams(t *testing.T) {
	cv := NewCountVectorizer().WithNgramRange(1, 2)
	docs := []string{"the cat sat"}
	_ = cv.FitTexts(docs)
	vocab := cv.Vocabulary()
	// Should contain unigrams and bigrams
	if _, ok := vocab["the"]; !ok {
		t.Error("missing unigram 'the'")
	}
	if _, ok := vocab["the cat"]; !ok {
		t.Error("missing bigram 'the cat'")
	}
	if _, ok := vocab["cat sat"]; !ok {
		t.Error("missing bigram 'cat sat'")
	}
}

func TestCountVectorizerVocabulary(t *testing.T) {
	cv := NewCountVectorizer()
	docs := []string{"cat dog", "fish"}
	_ = cv.FitTexts(docs)
	vocab := cv.Vocabulary()
	// Copy should not affect original
	vocab["new_term"] = 999
	if _, ok := cv.Vocabulary()["new_term"]; ok {
		t.Error("Vocabulary should return a copy")
	}
}

func TestCountVectorizerVocabularyNotFitted(t *testing.T) {
	cv := NewCountVectorizer()
	if cv.Vocabulary() != nil {
		t.Fatal("expected nil before fit")
	}
}

func TestCountVectorizerFeatureNames(t *testing.T) {
	cv := NewCountVectorizer()
	docs := []string{"cat dog", "fish"}
	_ = cv.FitTexts(docs)
	names, err := cv.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	// Sorted alphabetically: cat, dog, fish
	if len(names) != 3 || names[0] != "cat" || names[1] != "dog" || names[2] != "fish" {
		t.Errorf("expected [cat, dog, fish], got %v", names)
	}
}

func TestCountVectorizerFeatureNamesNotFitted(t *testing.T) {
	cv := NewCountVectorizer()
	_, err := cv.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestCountVectorizerNotFitted(t *testing.T) {
	cv := NewCountVectorizer()
	_, err := cv.TransformTexts([]string{"hello"})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestCountVectorizerEmptyCorpus(t *testing.T) {
	cv := NewCountVectorizer()
	err := cv.FitTexts([]string{})
	if err == nil {
		t.Fatal("expected error for empty corpus")
	}
}

func TestCountVectorizerSerialization(t *testing.T) {
	cv := NewCountVectorizer().WithMaxFeatures(10)
	docs := []string{"the cat sat", "the dog ran"}
	_ = cv.FitTexts(docs)

	data, err := cv.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	cv2 := &CountVectorizer{}
	if err := cv2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	r1, _ := cv.TransformTexts([]string{"cat dog"})
	r2, _ := cv2.TransformTexts([]string{"cat dog"})
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "cv serial "+itoa(i))
	}
}

func TestCountVectorizerUnmarshalError(t *testing.T) {
	cv := &CountVectorizer{}
	err := cv.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCountVectorizerJSONValid(t *testing.T) {
	cv := NewCountVectorizer()
	_ = cv.FitTexts([]string{"hello world"})
	data, _ := cv.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestCountVectorizerFitTransformTexts(t *testing.T) {
	cv := NewCountVectorizer()
	docs := []string{"cat dog", "fish"}
	Xt, err := cv.FitTransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[0] != 2 {
		t.Fatalf("expected 2 docs, got %d", Xt.Shape()[0])
	}
}

func TestCountVectorizerFitTransformTextsError(t *testing.T) {
	cv := NewCountVectorizer()
	_, err := cv.FitTransformTexts([]string{})
	if err == nil {
		t.Fatal("expected error for empty corpus")
	}
}

func TestCountVectorizerNDArrayInterfaceErrors(t *testing.T) {
	cv := NewCountVectorizer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	// Fit via NDArray → error (must use FitTexts)
	err := cv.Fit(X)
	if err == nil {
		t.Fatal("expected error from Fit(NDArray)")
	}
	// Transform via NDArray → error
	_, err = cv.Transform(X)
	if err == nil {
		t.Fatal("expected error from Transform(NDArray)")
	}
	// FitTransform via NDArray → error
	_, err = cv.FitTransform(X)
	if err == nil {
		t.Fatal("expected error from FitTransform(NDArray)")
	}
}

func TestCountVectorizerTrigramRange(t *testing.T) {
	cv := NewCountVectorizer().WithNgramRange(2, 3)
	docs := []string{"a b c d"}
	_ = cv.FitTexts(docs)
	vocab := cv.Vocabulary()
	// Bigrams: "a b", "b c", "c d"
	// Trigrams: "a b c", "b c d"
	if _, ok := vocab["a b"]; !ok {
		t.Error("missing bigram 'a b'")
	}
	if _, ok := vocab["a b c"]; !ok {
		t.Error("missing trigram 'a b c'")
	}
	// No unigrams
	if _, ok := vocab["a"]; ok {
		t.Error("unigram 'a' should not be present with ngram_range=(2,3)")
	}
}

func TestCountVectorizerUnicodeText(t *testing.T) {
	cv := NewCountVectorizer()
	docs := []string{"你好 世界", "hello world"}
	err := cv.FitTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	Xt, err := cv.TransformTexts(docs)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[0] != 2 {
		t.Fatalf("expected 2 docs, got %d", Xt.Shape()[0])
	}
}

func TestCountVectorizerUnseenToken(t *testing.T) {
	cv := NewCountVectorizer()
	_ = cv.FitTexts([]string{"cat dog"})
	Xt, err := cv.TransformTexts([]string{"fish bird"})
	if err != nil {
		t.Fatal(err)
	}
	// All zeros — no tokens in vocabulary
	for _, v := range Xt.Data() {
		assertNear(t, v, 0.0, "unseen token should be 0")
	}
}

// ==================== Cross-validation ====================

type fixtureFile struct {
	Generator string     `json:"generator"`
	TestCases []testCase `json:"test_cases"`
}

type testCase struct {
	Name     string         `json:"name"`
	Category string         `json:"category"`
	Input    map[string]any `json:"input"`
	Expected map[string]any `json:"expected"`
}

func loadFixtures(t *testing.T) []testCase {
	t.Helper()
	data, err := os.ReadFile("../../../tests/fixtures/prep/fixtures.json")
	if err != nil {
		t.Skipf("fixtures not found: %v", err)
		return nil
	}
	var f fixtureFile
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("failed to parse fixtures: %v", err)
	}
	return f.TestCases
}

func TestCountVectorizerWithCustomTokenizer(t *testing.T) {
	tok := NewTokenizer().WithLowercase(false).WithMinTokenLength(4)
	cv := NewCountVectorizer().WithTokenizer(tok)
	docs := []string{"The big brown fox"}
	_ = cv.FitTexts(docs)
	vocab := cv.Vocabulary()
	// Min length 4 → "The" (3 chars) dropped, "big" (3) dropped
	if _, ok := vocab["the"]; ok {
		t.Error("'the' should be dropped (3 chars, min=4)")
	}
	if _, ok := vocab["brown"]; !ok {
		t.Error("'brown' should be in vocabulary")
	}
}

func TestCountVectorizerMaxDfVeryLow(t *testing.T) {
	// Very low maxDf fraction → maxDfCount computes to <1, clamped to 1
	cv := NewCountVectorizer().WithMaxDf(0.01)
	docs := []string{"cat dog", "cat bird"}
	_ = cv.FitTexts(docs)
	// maxDfCount = 0.01 * 2 = 0.02 → clamped to 1
	// All tokens have df >= 1, only "cat" has df=2 → "cat" removed
	vocab := cv.Vocabulary()
	if _, ok := vocab["cat"]; ok {
		t.Error("'cat' should be removed with very low max_df")
	}
}

func TestTokenizerNoStripWhitespace(t *testing.T) {
	tok := NewTokenizer().WithLowercase(false)
	tok.stripWhitespace = false
	tokens := tok.Tokenize("  hello  world  ")
	// Without strip, leading/trailing spaces preserved in input
	// But FieldsFunc still splits on whitespace
	if len(tokens) < 2 {
		t.Errorf("expected at least 2 tokens, got %v", tokens)
	}
}

func TestCrossValCountVectorizer(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "count_vectorizer" {
			continue
		}
		docsRaw := tc.Input["docs"].([]any)
		docs := make([]string, len(docsRaw))
		for i, d := range docsRaw {
			docs[i] = d.(string)
		}

		cv := NewCountVectorizer()
		Xt, err := cv.FitTransformTexts(docs)
		if err != nil {
			t.Fatal(err)
		}

		expectedNFeatures := int(tc.Expected["n_features"].(float64))
		if Xt.Shape()[1] != expectedNFeatures {
			t.Errorf("expected %d features, got %d", expectedNFeatures, Xt.Shape()[1])
		}

		// Verify vocabulary matches sklearn
		expectedVocab := tc.Expected["vocabulary"].(map[string]any)
		goVocab := cv.Vocabulary()
		for term, skIdx := range expectedVocab {
			goIdx, ok := goVocab[term]
			if !ok {
				t.Errorf("missing term %q in vocabulary", term)
				continue
			}
			// Indices may differ (different sort order) — verify term exists
			_ = goIdx
			_ = skIdx
		}
		if len(goVocab) != len(expectedVocab) {
			t.Errorf("vocabulary size mismatch: go=%d, sklearn=%d", len(goVocab), len(expectedVocab))
		}

		// Verify count values match (reorder columns to match sklearn vocabulary order)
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
				if math.Abs(goVal-skVal) > 1e-10 {
					t.Errorf("doc %d term %q: go=%f, sklearn=%f", i, skTerm, goVal, skVal)
				}
			}
		}
	}
}
