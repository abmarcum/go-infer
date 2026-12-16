package reasoning

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// CalculatorToolSchema returns an OpenAI-compatible function definition for mathematical calculation.
func CalculatorToolSchema() map[string]interface{} {
	return map[string]interface{}{
		"type": "function",
		"function": map[string]interface{}{
			"name":        "calculator",
			"description": "Safely evaluates mathematical expressions (arithmetic, exponents, powers, sqrt, abs, trigonometric, logarithms, factorial) with exact numerical precision.",
			"parameters": map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"expression": map[string]interface{}{
						"type":        "string",
						"description": "The mathematical expression to evaluate, e.g. '(15 * 24) + sqrt(144)' or '2^10'",
					},
				},
				"required": []string{"expression"},
			},
		},
	}
}

// ExecuteMathTool parses a JSON arguments payload or direct string expression and returns the exact math result.
func ExecuteMathTool(argsOrExpr string) (string, error) {
	trimmed := strings.TrimSpace(argsOrExpr)
	if trimmed == "" {
		return "", fmt.Errorf("empty calculation input")
	}

	expr := trimmed
	// Try unmarshaling as JSON
	var payload struct {
		Expression string `json:"expression"`
		Expr       string `json:"expr"`
	}
	if err := json.Unmarshal([]byte(trimmed), &payload); err == nil {
		if payload.Expression != "" {
			expr = payload.Expression
		} else if payload.Expr != "" {
			expr = payload.Expr
		}
	}

	_, strVal, err := EvaluateMath(expr)
	if err != nil {
		return "", fmt.Errorf("calc error on '%s': %w", expr, err)
	}

	return strVal, nil
}

var (
	// Matches ```calc\n<expr>\n``` or ```math\n<expr>\n```
	calcCodeBlockRegex = regexp.MustCompile("(?s)```(?:calc|math)\n(.*?)\n```")
	// Matches <<calc: <expr>>> or <<math: <expr>>>
	inlineCalcTagRegex = regexp.MustCompile(`<<\s*(?:calc|math):\s*([^>]+)>>`)
)

func replaceSubmatchSinglePass(input string, re *regexp.Regexp, transform func(full, sub string) (string, bool)) (string, bool) {
	indices := re.FindAllStringSubmatchIndex(input, -1)
	if len(indices) == 0 {
		return input, false
	}
	var sb strings.Builder
	sb.Grow(len(input))
	last := 0
	modified := false
	for _, loc := range indices {
		sb.WriteString(input[last:loc[0]])
		full := input[loc[0]:loc[1]]
		if len(loc) >= 4 && loc[2] >= 0 && loc[3] >= 0 {
			if repl, ok := transform(full, input[loc[2]:loc[3]]); ok {
				sb.WriteString(repl)
				modified = true
				last = loc[1]
				continue
			}
		}
		sb.WriteString(full)
		last = loc[1]
	}
	sb.WriteString(input[last:])
	return sb.String(), modified
}

// ProcessInlineMath scans text for embedded math execution markers, evaluates them, and appends the computed result.
func ProcessInlineMath(text string) (string, bool) {
	res, mod1 := replaceSubmatchSinglePass(text, calcCodeBlockRegex, func(_, sub string) (string, bool) {
		expr := strings.TrimSpace(sub)
		if val, err := ExecuteMathTool(expr); err == nil {
			return fmt.Sprintf("```math\n%s\n--> result: %s\n```", expr, val), true
		}
		return "", false
	})

	res, mod2 := replaceSubmatchSinglePass(res, inlineCalcTagRegex, func(_, sub string) (string, bool) {
		expr := strings.TrimSpace(sub)
		if strings.Contains(expr, "=") {
			return "", false
		}
		if val, err := ExecuteMathTool(expr); err == nil {
			return fmt.Sprintf("<<calc: %s = %s>>", expr, val), true
		}
		return "", false
	})

	return res, mod1 || mod2
}
