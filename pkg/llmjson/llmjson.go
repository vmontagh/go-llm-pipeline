// Package llmjson finds JSON objects in LLM output and repairs the ways models
// commonly break them: surrounding prose or code fences, trailing or missing
// commas, comments, single-quoted strings, Python literals, invalid escapes,
// raw control characters and truncation. Repair never changes the text of a
// string value, and an object it cannot repair is skipped rather than guessed.
package llmjson

import "strings"

// maxDepth bounds nesting, counting the outer object, to encoding/json's limit
// so output stays valid and hostile input cannot exhaust the stack.
const maxDepth = 10_000

const (
	codeFence   = "```"
	spaceChars  = " \t\r\n"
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
	inFence := false
	for i := 0; ; {
		n := strings.IndexByte(text[i:], '{')
		if n < 0 {
			return objs
		}
		start := i + n
		if strings.Count(text[i:start], codeFence)%2 == 1 {
			inFence = !inFence
		}
		p := &parser{in: text, end: len(text), pos: start, inFence: inFence}
		if p.object(1) == ok {
			objs = append(objs, string(p.out))
			i = p.pos
			continue
		}
		// Objects nested in a rejected one belong to it, so skip all of it.
		i = max(p.pos, skipSpan(text, start, inFence))
	}
}

// fenceLine reports whether s, which starts with a line break, continues with
// a line that starts with a code fence. Only such a fence closes a fenced
// block, so backticks inside a line of JSON stay part of it.
func fenceLine(s string) bool {
	s = strings.TrimPrefix(s, "\r")
	s = strings.TrimPrefix(s, "\n")
	return strings.HasPrefix(strings.TrimLeft(s, " \t"), codeFence)
}

// skipSpan returns the end of the brace-balanced span that starts at start,
// or where a code fence or the text ends first. Braces inside strings and
// comments do not count. An apostrophe starts a string only where a key or
// value can, since prose uses it too.
func skipSpan(text string, start int, inFence bool) int {
	depth := 0
	var prev byte
	for i := start; i < len(text); i++ {
		c, rest := text[i], text[i:]
		switch {
		case strings.HasPrefix(rest, codeFence):
			return i
		case strings.HasPrefix(rest, "//"):
			i += newlineOrEnd(rest) - 1
			continue
		case strings.HasPrefix(rest, "/*"):
			n := strings.Index(rest[2:], "*/")
			if n < 0 {
				return len(text)
			}
			i += n + len("/**/") - 1
			continue
		case c == '"' || c == '\'' && strings.IndexByte("{[,:", prev) >= 0:
			i = stringEnd(text, i, inFence)
		case c == '{' || c == '[':
			depth++
		case c == '}' || c == ']':
			depth--
			if depth == 0 {
				return i + 1
			}
		}
		if strings.IndexByte(spaceChars, c) < 0 {
			prev = c
		}
	}
	return len(text)
}

// stringEnd returns the index of the quote that closes the string starting
// at i, or where the string is cut off: before a closing code fence in a
// fenced block, or at the last index of text.
func stringEnd(text string, i int, inFence bool) int {
	quote := text[i]
	for i++; i < len(text); i++ {
		switch c := text[i]; {
		case c == '\\':
			i++
		case c == quote:
			return i
		case inFence && (c == '\r' || c == '\n') && fenceLine(text[i:]):
			return i
		}
	}
	return len(text) - 1
}

type result int

const (
	ok result = iota
	// incomplete means the input ended inside the value, which is dropped.
	incomplete
	bad
)

type parser struct {
	in      string
	end     int  // a code fence ends the input early
	inFence bool // the object starts inside a code fence
	pos     int
	out     []byte
}

func (p *parser) eof() bool { return p.pos >= p.end }

// atEnd reports whether only whitespace, comments or a code fence remain, so
// an unfinished token there was cut off rather than malformed.
func (p *parser) atEnd() bool {
	pos := p.pos
	p.skipSpace()
	end := p.eof()
	p.pos = pos
	return end
}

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
		case strings.IndexByte(spaceChars, rest[0]) >= 0:
			p.pos++
		default:
			return
		}
	}
}

func newlineOrEnd(s string) int {
	if n := strings.IndexAny(s, "\r\n"); n >= 0 {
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
// input ends before the closing quote; the string is closed either way. In a
// fenced block, a line starting with a code fence ends the input, so a string
// left open does not take in the fence and the text after it.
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
			if !p.escape(quote) {
				p.pos = p.end
			}
		case p.inFence && (c == '\r' || c == '\n') && fenceLine(p.in[p.pos:p.end]):
			p.end = p.pos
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

// escape copies the escape sequence at p.pos in a string quoted by quote. An
// invalid escape keeps its backslash as text. It reports false when the input
// ends mid-escape.
func (p *parser) escape(quote byte) bool {
	rest := p.in[p.pos:p.end]
	if len(rest) < len(`\x`) {
		return false
	}
	switch e := rest[1]; {
	case strings.IndexByte(`"\/bfnrt`, e) >= 0:
		p.out = append(p.out, rest[:2]...)
		p.pos += 2
	case e == '\'' && quote == '\'':
		p.out = append(p.out, '\'')
		p.pos += 2
	case e == 'u':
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
	n := numberPrefix(num)
	// A number cut off by the end of the input keeps its longest valid prefix.
	if (n == 0 || n < len(num)) && !p.atEnd() {
		return bad
	}
	if n == 0 {
		return incomplete
	}
	p.out = append(p.out, num[:n]...)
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
	if word != "" && p.atEnd() {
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

// numberPrefix returns the length of the longest prefix of s that is a JSON
// number, or 0 if there is none.
func numberPrefix(s string) int {
	i := 0
	if i < len(s) && s[i] == '-' {
		i++
	}
	switch {
	case i < len(s) && s[i] == '0':
		i++
	case i < len(s) && '1' <= s[i] && s[i] <= '9':
		i = digitsEnd(s, i)
	default:
		return 0
	}
	valid := i
	if i < len(s) && s[i] == '.' {
		if j := digitsEnd(s, i+1); j > i+1 {
			valid, i = j, j
		} else {
			return valid
		}
	}
	if i < len(s) && (s[i] == 'e' || s[i] == 'E') {
		j := i + 1
		if j < len(s) && (s[j] == '+' || s[j] == '-') {
			j++
		}
		if k := digitsEnd(s, j); k > j {
			valid = k
		}
	}
	return valid
}

func digitsEnd(s string, i int) int {
	for i < len(s) && '0' <= s[i] && s[i] <= '9' {
		i++
	}
	return i
}
