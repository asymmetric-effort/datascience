// Package latex provides LaTeX math rendering and TikZ/PGFPlots export.
package latex

import (
	"strings"
	"unicode/utf8"
)

// greekLetters maps LaTeX Greek letter commands to Unicode characters.
var greekLetters = map[string]string{
	`\alpha`: "α", `\beta`: "β", `\gamma`: "γ", `\delta`: "δ",
	`\epsilon`: "ε", `\zeta`: "ζ", `\eta`: "η", `\theta`: "θ",
	`\iota`: "ι", `\kappa`: "κ", `\lambda`: "λ", `\mu`: "μ",
	`\nu`: "ν", `\xi`: "ξ", `\pi`: "π", `\rho`: "ρ",
	`\sigma`: "σ", `\tau`: "τ", `\upsilon`: "υ", `\phi`: "φ",
	`\chi`: "χ", `\psi`: "ψ", `\omega`: "ω",
	`\Gamma`: "Γ", `\Delta`: "Δ", `\Theta`: "Θ", `\Lambda`: "Λ",
	`\Xi`: "Ξ", `\Pi`: "Π", `\Sigma`: "Σ", `\Phi`: "Φ",
	`\Psi`: "Ψ", `\Omega`: "Ω",
}

// mathSymbols maps LaTeX math symbols to Unicode.
var mathSymbols = map[string]string{
	`\pm`: "±", `\times`: "×", `\div`: "÷",
	`\leq`: "≤", `\geq`: "≥", `\neq`: "≠", `\approx`: "≈",
	`\infty`: "∞", `\partial`: "∂", `\nabla`: "∇",
	`\sum`: "Σ", `\prod`: "Π", `\int`: "∫",
	`\sqrt`: "√", `\cdot`: "·", `\ldots`: "…",
	`\in`: "∈", `\subset`: "⊂", `\cup`: "∪", `\cap`: "∩",
	`\forall`: "∀", `\exists`: "∃",
	`\langle`: "⟨", `\rangle`: "⟩",
	`\leftarrow`: "←", `\rightarrow`: "→",
}

// MathSegment represents a segment of text, either plain or math.
type MathSegment struct {
	Text    string
	IsMath  bool
	Sub     string // subscript text
	Sup     string // superscript text
	IsFrac  bool   // fraction
	FracNum string // numerator
	FracDen string // denominator
}

// ParseMath splits a string into plain text and math segments.
// Math is delimited by $ signs.
func ParseMath(s string) []MathSegment {
	var segments []MathSegment
	for {
		idx := strings.Index(s, "$")
		if idx < 0 {
			if s != "" {
				segments = append(segments, MathSegment{Text: s})
			}
			break
		}
		if idx > 0 {
			segments = append(segments, MathSegment{Text: s[:idx]})
		}
		s = s[idx+1:]
		end := strings.Index(s, "$")
		if end < 0 {
			// Unmatched $ — treat rest as literal
			segments = append(segments, MathSegment{Text: "$" + s})
			break
		}
		mathStr := s[:end]
		s = s[end+1:]
		segments = append(segments, parseMathContent(mathStr))
	}
	return segments
}

// parseMathContent parses the content inside $...$.
func parseMathContent(s string) MathSegment {
	seg := MathSegment{IsMath: true}

	// Check for \frac{num}{den}
	if strings.HasPrefix(s, `\frac{`) {
		rest := s[6:]
		depth := 1
		numEnd := -1
		for i := 0; i < len(rest); i++ {
			if rest[i] == '{' {
				depth++
			} else if rest[i] == '}' {
				depth--
				if depth == 0 {
					numEnd = i
					break
				}
			}
		}
		if numEnd >= 0 {
			seg.IsFrac = true
			seg.FracNum = RenderMathToUnicode(rest[:numEnd])
			rest = rest[numEnd+1:]
			if strings.HasPrefix(rest, "{") {
				rest = rest[1:]
				denEnd := strings.Index(rest, "}")
				if denEnd >= 0 {
					seg.FracDen = RenderMathToUnicode(rest[:denEnd])
				}
			}
			return seg
		}
	}

	// Handle subscripts and superscripts
	rendered := RenderMathToUnicode(s)

	// Extract sub/superscripts
	subIdx := strings.Index(s, "_")
	supIdx := strings.Index(s, "^")

	if subIdx >= 0 || supIdx >= 0 {
		// Base text (before any _ or ^)
		minIdx := len(s)
		if subIdx >= 0 && subIdx < minIdx {
			minIdx = subIdx
		}
		if supIdx >= 0 && supIdx < minIdx {
			minIdx = supIdx
		}
		seg.Text = RenderMathToUnicode(s[:minIdx])

		if subIdx >= 0 {
			seg.Sub = extractBraced(s[subIdx+1:])
		}
		if supIdx >= 0 {
			seg.Sup = extractBraced(s[supIdx+1:])
		}
	} else {
		seg.Text = rendered
	}

	return seg
}

// extractBraced extracts content from {braces} or single character.
func extractBraced(s string) string {
	if len(s) == 0 {
		return ""
	}
	if s[0] == '{' {
		end := strings.Index(s, "}")
		if end > 0 {
			return RenderMathToUnicode(s[1:end])
		}
	}
	// Single character/rune
	r, size := utf8.DecodeRuneInString(s)
	if r == '\\' {
		// It's a command like \alpha
		end := size
		for end < len(s) && s[end] != ' ' && s[end] != '_' && s[end] != '^' && s[end] != '{' && s[end] != '}' {
			end++
		}
		return RenderMathToUnicode(s[:end])
	}
	return string(r)
}

// RenderMathToUnicode replaces LaTeX commands with Unicode equivalents.
func RenderMathToUnicode(s string) string {
	// Sort commands by length descending to prevent partial matches
	// (e.g., \in matching inside \infty)
	sorted := sortedReplacements()
	for _, r := range sorted {
		s = strings.ReplaceAll(s, r.cmd, r.uni)
	}
	// Remove remaining braces
	s = strings.ReplaceAll(s, "{", "")
	s = strings.ReplaceAll(s, "}", "")
	return s
}

type replacement struct {
	cmd string
	uni string
}

// sortedReplacements returns all LaTeX commands sorted by length descending.
func sortedReplacements() []replacement {
	var all []replacement
	for cmd, uni := range greekLetters {
		all = append(all, replacement{cmd, uni})
	}
	for cmd, uni := range mathSymbols {
		all = append(all, replacement{cmd, uni})
	}
	// Sort by command length descending (longest first prevents partial matches)
	for i := 0; i < len(all)-1; i++ {
		for j := i + 1; j < len(all); j++ {
			if len(all[j].cmd) > len(all[i].cmd) {
				all[i], all[j] = all[j], all[i]
			}
		}
	}
	return all
}

// RenderToPlainText converts a LaTeX math string to plain Unicode text.
// Subscripts/superscripts are rendered inline (e.g., x₁, x²).
func RenderToPlainText(s string) string {
	segments := ParseMath(s)
	var b strings.Builder
	for _, seg := range segments {
		if !seg.IsMath {
			b.WriteString(seg.Text)
			continue
		}
		if seg.IsFrac {
			b.WriteString(seg.FracNum)
			b.WriteString("/")
			b.WriteString(seg.FracDen)
			continue
		}
		b.WriteString(seg.Text)
		if seg.Sub != "" {
			b.WriteString(toSubscript(seg.Sub))
		}
		if seg.Sup != "" {
			b.WriteString(toSuperscript(seg.Sup))
		}
	}
	return b.String()
}

var subscriptMap = map[rune]rune{
	'0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄',
	'5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉',
	'i': 'ᵢ', 'j': 'ⱼ', 'n': 'ₙ', 'k': 'ₖ',
}

var superscriptMap = map[rune]rune{
	'0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
	'5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
	'n': 'ⁿ', 'i': 'ⁱ',
}

func toSubscript(s string) string {
	var b strings.Builder
	for _, r := range s {
		if sub, ok := subscriptMap[r]; ok {
			b.WriteRune(sub)
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func toSuperscript(s string) string {
	var b strings.Builder
	for _, r := range s {
		if sup, ok := superscriptMap[r]; ok {
			b.WriteRune(sup)
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}
