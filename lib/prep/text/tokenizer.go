// Package text provides text preprocessing transformers for converting
// raw text documents into numerical feature matrices.
package text

import (
	"regexp"
	"strings"
	"unicode"
)

// Tokenizer splits text documents into tokens (words).
type Tokenizer struct {
	lowercase       bool
	stripWhitespace bool
	minTokenLength  int
	maxTokenLength  int
	pattern         *regexp.Regexp // custom split pattern; nil = whitespace
	stopwords       map[string]bool
}

// NewTokenizer creates a new Tokenizer with default options (whitespace split, lowercase).
func NewTokenizer() *Tokenizer {
	return &Tokenizer{lowercase: true, stripWhitespace: true}
}

// WithLowercase sets whether to lowercase tokens.
func (t *Tokenizer) WithLowercase(v bool) *Tokenizer {
	t.lowercase = v
	return t
}

// WithMinTokenLength sets the minimum token length (tokens shorter are dropped).
func (t *Tokenizer) WithMinTokenLength(n int) *Tokenizer {
	t.minTokenLength = n
	return t
}

// WithMaxTokenLength sets the maximum token length (tokens longer are dropped).
func (t *Tokenizer) WithMaxTokenLength(n int) *Tokenizer {
	t.maxTokenLength = n
	return t
}

// WithPattern sets a custom regex pattern for splitting. The pattern defines
// what constitutes a token (not the separator). Tokens are found by FindAllString.
func (t *Tokenizer) WithPattern(pattern string) *Tokenizer {
	t.pattern = regexp.MustCompile(pattern)
	return t
}

// WithStopwords sets the stopword list. Tokens matching stopwords are removed.
func (t *Tokenizer) WithStopwords(words []string) *Tokenizer {
	t.stopwords = make(map[string]bool, len(words))
	for _, w := range words {
		t.stopwords[strings.ToLower(w)] = true
	}
	return t
}

// Tokenize splits a single document into tokens.
func (t *Tokenizer) Tokenize(text string) []string {
	if t.stripWhitespace {
		text = strings.TrimSpace(text)
	}

	var raw []string
	if t.pattern != nil {
		raw = t.pattern.FindAllString(text, -1)
	} else {
		raw = strings.FieldsFunc(text, func(r rune) bool {
			return unicode.IsSpace(r)
		})
	}

	tokens := make([]string, 0, len(raw))
	for _, token := range raw {
		if t.stripWhitespace {
			token = strings.TrimSpace(token)
		}
		if t.lowercase {
			token = strings.ToLower(token)
		}
		if token == "" {
			continue // defensive: FieldsFunc and regex FindAllString never produce empty tokens
		}
		if t.minTokenLength > 0 && len(token) < t.minTokenLength {
			continue
		}
		if t.maxTokenLength > 0 && len(token) > t.maxTokenLength {
			continue
		}
		if t.stopwords != nil && t.stopwords[strings.ToLower(token)] {
			continue
		}
		tokens = append(tokens, token)
	}

	return tokens
}

// TokenizeAll tokenizes multiple documents.
func (t *Tokenizer) TokenizeAll(texts []string) [][]string {
	result := make([][]string, len(texts))
	for i, text := range texts {
		result[i] = t.Tokenize(text)
	}
	return result
}

// EnglishStopwords returns a basic list of English stopwords.
func EnglishStopwords() []string {
	return []string{
		"a", "an", "and", "are", "as", "at", "be", "but", "by",
		"for", "if", "in", "into", "is", "it", "its",
		"no", "not", "of", "on", "or", "such",
		"that", "the", "their", "then", "there", "these",
		"they", "this", "to", "was", "will", "with",
		"i", "me", "my", "myself", "we", "our", "ours",
		"you", "your", "yours", "he", "him", "his",
		"she", "her", "hers", "it", "its",
		"them", "what", "which", "who", "whom",
		"do", "does", "did", "doing",
		"have", "has", "had", "having",
		"am", "been", "being",
		"would", "should", "could",
		"can", "may", "might", "must", "shall",
		"about", "above", "after", "again", "all",
		"also", "any", "because", "before", "between",
		"both", "during", "each", "few", "from",
		"further", "get", "got", "has", "here",
		"how", "just", "more", "most", "much",
		"now", "only", "other", "out", "over",
		"own", "same", "so", "some", "still",
		"than", "those", "through", "too", "under",
		"until", "up", "very", "when", "where",
		"while", "why",
	}
}
