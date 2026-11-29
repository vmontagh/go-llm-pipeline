// Package llmjson finds JSON objects in LLM output and repairs the ways models
// commonly break them: surrounding prose or code fences, trailing or missing
// commas, comments, single-quoted strings, Python literals, invalid escapes,
// raw control characters and truncation. Repair never changes the text of a
// string value, and an object it cannot repair is skipped rather than guessed.
package llmjson

import (
	"encoding/json"
	"strings"
)

// maxDepth bounds nesting so hostile input cannot exhaust the stack.
const maxDepth = 10_000

const (
	codeFence   = "```"
	quoteChars  = `"'`
	numberChars = "+-0123456789.eE"
	jsonTrue    = "true"
	jsonFalse   = "false"
	jsonNull    = "null"
)

// literals maps the JSON and Python spellings of literals to JSON.
var literals = map[string]string{
	jsonTrue: jsonTrue, jsonFalse: jsonFalse, jsonNull: jsonNull,
	"True": jsonTrue, "False": jsonFalse, "None": jsonNull,
}

// Objects returns every top-level JSON object in text, in order, each as
// valid, compact JSON. Objects nested inside a returned object, or inside an
// object that could not be repaired, are not returned separately.
func Objects(text string) []string {
	var objs []string
	for i := 0; ; {
		start := strings.IndexByte(text[i:], '{')
		if start < 0 {
			return objs
		}
		p := &parser{in: text, end: len(text), pos: i + start}
		if p.object(0) == ok {
			objs = append(objs, string(p.out))
		}
		i = max(p.pos, i+start+1)
	}
}

type result int

const (
	ok result = iota
	// incomplete means the input ended inside the value, which is dropped.
	incomplete
	bad
)

type parser struct {
	in  string
	end int // a code fence ends the input early
	pos int
	out []byte
}

func (p *parser) eof() bool { return p.pos >= p.end }

func (p *parser) peek() byte { return p.in[p.pos] }

// skipSpace skips whitespace and comments. A code fence marks the end of the
// input, so an object truncated inside a fence is closed there.
func (p *parser) skipSpace() {
	for !p.eof() {
		rest := p.in[p.pos:p.end]
		switch {
		case strings.HasPrefix(rest, codeFence):
			p.end = p.pos
		case strings.HasPrefix(rest, "//"):
			p.pos += newlineOrEnd(rest)
		case strings.HasPrefix(rest, "/*"):
			if n := strings.Index(rest[2:], "*/"); n >= 0 {
				p.pos += n + len("/**/")
			} else {
				p.pos = p.end
			}
		case strings.IndexByte(" \t\r\n", rest[0]) >= 0:
			p.pos++
		default:
			return
		}
	}
}

func newlineOrEnd(s string) int {
	if n := strings.IndexByte(s, '\n'); n >= 0 {
		return n
	}
	return len(s)
}

func (p *parser) object(depth int) result {
	if depth > maxDepth {
		return bad
	}
	p.pos++
	p.out = append(p.out, '{')
	first := true
	for {
		p.skipSpace()
		if p.eof() {
			break
		}
		switch p.peek() {
		case '}':
			p.pos++
			p.out = append(p.out, '}')
			return ok
		case ']':
			// A mismatched closer most likely means this '}' is missing.
			p.out = append(p.out, '}')
			return ok
		case ',':
			p.pos++
			continue
		}
		mark := len(p.out)
		if !first {
			p.out = append(p.out, ',')
		}
		switch p.member(depth) {
		case incomplete:
			p.out = p.out[:mark]
		case bad:
			return bad
		}
		first = false
	}
	p.out = append(p.out, '}')
	return ok
}

func (p *parser) member(depth int) result {
	if !isQuote(p.peek()) {
		return bad
	}
	if !p.str() {
		return incomplete
	}
	p.skipSpace()
	if p.eof() {
		return incomplete
	}
	if p.peek() != ':' {
		return bad
	}
	p.pos++
	p.out = append(p.out, ':')
	p.skipSpace()
	if p.eof() {
		return incomplete
	}
	return p.value(depth)
}

func (p *parser) array(depth int) result {
	if depth > maxDepth {
		return bad
	}
	p.pos++
	p.out = append(p.out, '[')
	first := true
	for {
		p.skipSpace()
		if p.eof() {
			break
		}
		switch p.peek() {
		case ']':
			p.pos++
			p.out = append(p.out, ']')
			return ok
		case '}':
			p.out = append(p.out, ']')
			return ok
		case ',':
			p.pos++
			continue
		}
		mark := len(p.out)
		if !first {
			p.out = append(p.out, ',')
		}
		switch p.value(depth) {
		case incomplete:
			p.out = p.out[:mark]
		case bad:
			return bad
		}
		first = false
	}
	p.out = append(p.out, ']')
	return ok
}

func (p *parser) value(depth int) result {
	switch c := p.peek(); {
	case c == '{':
		return p.object(depth + 1)
	case c == '[':
		return p.array(depth + 1)
	case isQuote(c):
		p.str()
		return ok
	case strings.IndexByte(numberChars, c) >= 0:
		return p.number()
	default:
		return p.literal()
	}
}

// str copies a quoted string as a JSON string. It reports false when the
// input ends before the closing quote; the string is closed either way.
func (p *parser) str() bool {
	quote := p.peek()
	p.pos++
	p.out = append(p.out, '"')
	for !p.eof() {
		c := p.peek()
		switch {
		case c == quote:
			p.pos++
			p.out = append(p.out, '"')
			return true
		case c == '\\':
			if !p.escape() {
				p.pos = p.end
			}
		case c == '"':
			p.pos++
			p.out = append(p.out, `\"`...)
		case c < ' ':
			p.pos++
			p.out = appendControl(p.out, c)
		default:
			p.pos++
			p.out = append(p.out, c)
		}
	}
	p.out = append(p.out, '"')
	return false
}

// escape copies the escape sequence at p.pos. An invalid escape keeps its
// backslash as text. It reports false when the input ends mid-escape.
func (p *parser) escape() bool {
	rest := p.in[p.pos:p.end]
	if len(rest) < len(`\x`) {
		return false
	}
	switch e := rest[1]; e {
	case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
		p.out = append(p.out, rest[:2]...)
		p.pos += 2
	case '\'':
		p.out = append(p.out, '\'')
		p.pos += 2
	case 'u':
		const unicodeEscapeLen = len(`\u0000`)
		hex := rest[2:min(len(rest), unicodeEscapeLen)]
		switch {
		case !isHex(hex):
			p.out = append(p.out, `\\`...)
			p.pos++
		case len(rest) < unicodeEscapeLen:
			return false
		default:
			p.out = append(p.out, rest[:unicodeEscapeLen]...)
			p.pos += unicodeEscapeLen
		}
	default:
		p.out = append(p.out, `\\`...)
		p.pos++
	}
	return true
}

func (p *parser) number() result {
	start := p.pos
	for !p.eof() && strings.IndexByte(numberChars, p.peek()) >= 0 {
		p.pos++
	}
	num := strings.TrimPrefix(p.in[start:p.pos], "+")
	if !p.eof() && !isNumber(num) {
		return bad
	}
	// A number cut off by the end of the input keeps its longest valid prefix.
	for num != "" && !isNumber(num) {
		num = num[:len(num)-1]
	}
	if num == "" {
		return incomplete
	}
	p.out = append(p.out, num...)
	return ok
}

func (p *parser) literal() result {
	start := p.pos
	for !p.eof() && isLetter(p.peek()) {
		p.pos++
	}
	word := p.in[start:p.pos]
	if lit, found := literals[word]; found {
		p.out = append(p.out, lit...)
		return ok
	}
	if p.eof() && word != "" {
		for spelling := range literals {
			if strings.HasPrefix(spelling, word) {
				return incomplete
			}
		}
	}
	return bad
}

func appendControl(out []byte, c byte) []byte {
	switch c {
	case '\n':
		return append(out, `\n`...)
	case '\r':
		return append(out, `\r`...)
	case '\t':
		return append(out, `\t`...)
	}
	const hexDigits = "0123456789abcdef"
	return append(out, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xf])
}

func isQuote(c byte) bool { return strings.IndexByte(quoteChars, c) >= 0 }

func isLetter(c byte) bool { return 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' }

func isHex(s string) bool {
	for i := range len(s) {
		if !strings.ContainsRune("0123456789abcdefABCDEF", rune(s[i])) {
			return false
		}
	}
	return true
}

// isNumber reports whether s is a JSON number. The leading-character check
// rejects forms json.Valid would accept only as other values.
func isNumber(s string) bool {
	return s != "" && (s[0] == '-' || '0' <= s[0] && s[0] <= '9') && json.Valid([]byte(s))
}
