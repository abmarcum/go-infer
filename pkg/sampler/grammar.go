package sampler

import (
	"strings"
	"unicode"
)

// JSONState tracks the parsing state for structured JSON decoding.
type JSONState int

const (
	JSONStateStart JSONState = iota
	JSONStateInObject
	JSONStateKey
	JSONStateColon
	JSONStateValue
	JSONStateCommaOrClose
	JSONStateInString
	JSONStateDone
)

// GrammarValidator enforces structural JSON constraints during autoregressive token generation.
type GrammarValidator struct {
	State        JSONState
	BraceDepth   int
	BracketDepth int
	InString     bool
	EscapeNext   bool
	Buffer       strings.Builder
}

// NewJSONGrammarValidator initializes a fresh JSON state validator.
func NewJSONGrammarValidator() *GrammarValidator {
	return &GrammarValidator{
		State: JSONStateStart,
	}
}

// Clone creates an independent copy of the validator state.
func (g *GrammarValidator) Clone() *GrammarValidator {
	clone := &GrammarValidator{
		State:        g.State,
		BraceDepth:   g.BraceDepth,
		BracketDepth: g.BracketDepth,
		InString:     g.InString,
		EscapeNext:   g.EscapeNext,
	}
	clone.Buffer.WriteString(g.Buffer.String())
	return clone
}

// Accepts checks if appending tokenStr keeps the JSON state valid with zero heap allocations.
func (g *GrammarValidator) Accepts(tokenStr string) bool {
	state := g.State
	braceDepth := g.BraceDepth
	bracketDepth := g.BracketDepth
	inString := g.InString
	escapeNext := g.EscapeNext

	for _, r := range tokenStr {
		if escapeNext {
			escapeNext = false
			continue
		}
		if r == '\\' && inString {
			escapeNext = true
			continue
		}
		if r == '"' {
			inString = !inString
			if !inString {
				if state == JSONStateKey {
					state = JSONStateColon
				} else if state == JSONStateValue || state == JSONStateInString {
					state = JSONStateCommaOrClose
				}
			} else {
				if state == JSONStateInObject {
					state = JSONStateKey
				} else if state == JSONStateValue {
					state = JSONStateInString
				}
			}
			continue
		}
		if inString {
			continue
		}
		if unicode.IsSpace(r) {
			continue
		}
		switch r {
		case '{':
			braceDepth++
			state = JSONStateInObject
		case '}':
			if braceDepth <= 0 {
				return false
			}
			braceDepth--
			if braceDepth == 0 && bracketDepth == 0 {
				state = JSONStateDone
			} else {
				state = JSONStateCommaOrClose
			}
		case '[':
			bracketDepth++
			state = JSONStateValue
		case ']':
			if bracketDepth <= 0 {
				return false
			}
			bracketDepth--
			if braceDepth == 0 && bracketDepth == 0 {
				state = JSONStateDone
			} else {
				state = JSONStateCommaOrClose
			}
		case ':':
			if state != JSONStateColon {
				return false
			}
			state = JSONStateValue
		case ',':
			if state != JSONStateCommaOrClose {
				return false
			}
			if braceDepth > 0 {
				state = JSONStateInObject
			} else {
				state = JSONStateValue
			}
		default:
			if state == JSONStateStart {
				return false
			} else if state == JSONStateInObject && r != '"' {
				return false
			}
		}
	}
	return true
}

// Process updates the grammar state machine with incoming characters.
func (g *GrammarValidator) Process(tokenStr string) bool {
	for _, r := range tokenStr {
		if g.EscapeNext {
			g.EscapeNext = false
			g.Buffer.WriteRune(r)
			continue
		}

		if r == '\\' && g.InString {
			g.EscapeNext = true
			g.Buffer.WriteRune(r)
			continue
		}

		if r == '"' {
			g.InString = !g.InString
			if !g.InString {
				if g.State == JSONStateKey {
					g.State = JSONStateColon
				} else if g.State == JSONStateValue || g.State == JSONStateInString {
					g.State = JSONStateCommaOrClose
				}
			} else {
				if g.State == JSONStateInObject {
					g.State = JSONStateKey
				} else if g.State == JSONStateValue {
					g.State = JSONStateInString
				}
			}
			g.Buffer.WriteRune(r)
			continue
		}

		if g.InString {
			g.Buffer.WriteRune(r)
			continue
		}

		// Whitespace outside strings is ignored in JSON state transitions
		if unicode.IsSpace(r) {
			g.Buffer.WriteRune(r)
			continue
		}

		switch r {
		case '{':
			g.BraceDepth++
			g.State = JSONStateInObject
		case '}':
			if g.BraceDepth <= 0 {
				return false
			}
			g.BraceDepth--
			if g.BraceDepth == 0 && g.BracketDepth == 0 {
				g.State = JSONStateDone
			} else {
				g.State = JSONStateCommaOrClose
			}
		case '[':
			g.BracketDepth++
			g.State = JSONStateValue
		case ']':
			if g.BracketDepth <= 0 {
				return false
			}
			g.BracketDepth--
			if g.BraceDepth == 0 && g.BracketDepth == 0 {
				g.State = JSONStateDone
			} else {
				g.State = JSONStateCommaOrClose
			}
		case ':':
			if g.State != JSONStateColon {
				return false
			}
			g.State = JSONStateValue
		case ',':
			if g.State != JSONStateCommaOrClose {
				return false
			}
			if g.BraceDepth > 0 {
				g.State = JSONStateInObject
			} else {
				g.State = JSONStateValue
			}
		default:
			// Numbers, booleans (true/false), null
			if g.State == JSONStateStart {
				return false // at JSON start, must be '{' or '['
			} else if g.State == JSONStateValue || g.State == JSONStateCommaOrClose {
				// valid scalar character (digit, t, f, n, etc.)
			} else if g.State == JSONStateInObject && r != '"' {
				return false // object key must be a quoted string
			}
		}
		g.Buffer.WriteRune(r)
	}

	return true
}

// ApplyJSONGrammarMask masks logits that violate JSON formatting if JSONOnly is active.
func ApplyJSONGrammarMask(logits []float32, vocab []string, validator *GrammarValidator) {
	if validator == nil {
		return
	}
	for i, logit := range logits {
		if logit <= -1e8 || i >= len(vocab) {
			continue
		}
		tokStr := vocab[i]
		if !validator.Accepts(tokStr) {
			logits[i] = -1e9
		}
	}
}

// ReasoningState tracks the generation phase of Chain-of-Thought reasoning.
type ReasoningState int

const (
	ReasoningStateStart ReasoningState = iota
	ReasoningStateThinking
	ReasoningStateAnswer
)

// ReasoningGrammarValidator enforces structured thinking tags (<think>...</think>) before solution generation.
type ReasoningGrammarValidator struct {
	State         ReasoningState
	Buffer        strings.Builder
	MinThinkLen   int // Minimum characters of reasoning required before closing </think>
	thinkStartEnd int // Byte offset right after opening "<think>"
}

// NewReasoningGrammarValidator creates a validator enforcing reasoning steps.
func NewReasoningGrammarValidator(minThinkLen int) *ReasoningGrammarValidator {
	return &ReasoningGrammarValidator{
		State:       ReasoningStateStart,
		MinThinkLen: minThinkLen,
	}
}

// Clone creates an independent copy of the reasoning validator.
func (r *ReasoningGrammarValidator) Clone() *ReasoningGrammarValidator {
	clone := &ReasoningGrammarValidator{
		State:         r.State,
		MinThinkLen:   r.MinThinkLen,
		thinkStartEnd: r.thinkStartEnd,
	}
	clone.Buffer.WriteString(r.Buffer.String())
	return clone
}

// Accepts checks if appending tokenStr keeps the reasoning state valid without copying the full history buffer.
func (r *ReasoningGrammarValidator) Accepts(tokenStr string) bool {
	switch r.State {
	case ReasoningStateAnswer:
		return !strings.Contains(tokenStr, "<think>")

	case ReasoningStateThinking:
		// Only inspect the tail window large enough to detect a split "</think>" tag
		cur := r.Buffer.String()
		const tailMax = 16
		tail := cur
		if len(tail) > tailMax {
			tail = tail[len(tail)-tailMax:]
		}
		window := tail + tokenStr
		if relIdx := strings.Index(window, "</think>"); relIdx != -1 {
			endIdx := len(cur) - len(tail) + relIdx
			if endIdx-r.thinkStartEnd < r.MinThinkLen {
				return false
			}
		}
		return true

	case ReasoningStateStart:
		trimmed := strings.TrimSpace(r.Buffer.String() + tokenStr)
		return strings.HasPrefix("<think>", trimmed) || strings.HasPrefix(trimmed, "<think>")
	}
	return true
}

// Process updates the reasoning state machine with incoming characters.
func (r *ReasoningGrammarValidator) Process(tokenStr string) bool {
	r.Buffer.WriteString(tokenStr)
	curText := r.Buffer.String()

	switch r.State {
	case ReasoningStateStart:
		trimmed := strings.TrimSpace(curText)
		if strings.HasPrefix("<think>", trimmed) || strings.HasPrefix(trimmed, "<think>") {
			if idx := strings.Index(curText, "<think>"); idx != -1 {
				r.thinkStartEnd = idx + len("<think>")
				r.State = ReasoningStateThinking
			}
			return true
		}
		return false

	case ReasoningStateThinking:
		if idx := strings.Index(curText[r.thinkStartEnd:], "</think>"); idx != -1 {
			if idx < r.MinThinkLen {
				return false // Closed think tag too early!
			}
			r.State = ReasoningStateAnswer
		}
		return true

	case ReasoningStateAnswer:
		if strings.Contains(tokenStr, "<think>") {
			return false
		}
		return true
	}

	return true
}

// ApplyReasoningGrammarMask masks logits that violate reasoning structure.
func ApplyReasoningGrammarMask(logits []float32, vocab []string, validator *ReasoningGrammarValidator) {
	if validator == nil {
		return
	}
	for i, logit := range logits {
		if logit <= -1e8 || i >= len(vocab) {
			continue
		}
		tokStr := vocab[i]
		if !validator.Accepts(tokStr) {
			logits[i] = -1e9
		}
	}
}

