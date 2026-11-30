// Package llmjson finds JSON objects in LLM output and repairs the ways models
// commonly break them: surrounding prose or code fences, trailing or missing
// commas, comments, single-quoted strings, Python literals, invalid escapes,
// raw control characters and truncation. Repair never changes the text of a
// string value. When an object cannot be repaired, the rest of its code block,
// or of the text, is skipped: guessing where the broken object ends could
// return data from inside it.
package llmjson

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// maxDepth bounds nesting, counting the outer object, to encoding/json's limit
// so output stays valid and hostile input cannot exhaust the stack.
const maxDepth = 10_000

// outermost is the depth of a top-level object.
const outermost = 1

// JSON punctuation and the other single characters the parser looks for.
const (
	objectOpen     = '{'
	objectClose    = '}'
	arrayOpen      = '['
	arrayClose     = ']'
	comma          = ','
	colon          = ':'
	doubleQuote    = '"'
	singleQuote    = '\''
	backslash      = '\\'
	plus           = '+'
	minus          = '-'
	zero           = '0'
	decimalPoint   = '.'
	carriageReturn = '\r'
	lineFeed       = '\n'
	tab            = '\t'
	firstPrintable = ' ' // bytes below it are control characters
)

// Character sets and multi-character tokens.
const (
	codeFence         = "```"
	lineComment       = "//"
	blockCommentStart = "/*"
	blockCommentEnd   = "*/"
	spaceChars        = " \t\r\n"
	lineBreaks        = "\r\n"
	indentChars       = " \t"
	quoteChars        = `"'`
	digits            = "0123456789"
	hexDigits         = "0123456789abcdefABCDEF"
	numberChars       = "+-0123456789.eE"
	exponentChars     = "eE"
	signChars         = "+-"
	simpleEscapes     = `"\/bfnrt` // the letters after a backslash in JSON escapes
)

// Escape sequences written to the output.
const (
	escapedQuote     = `\"`
	escapedBackslash = `\\`
	escapeLen        = len(`\n`)
	unicodeEscapeLen = len(`\u0000`)
	unicodeEscape    = 'u'
	controlEscape    = `\u%04x`
)

const (
	jsonTrue  = "true"
	jsonFalse = "false"
	jsonNull  = "null"
)

// literals maps the JSON and Python spellings of literals to JSON.
var literals = map[string]string{
	jsonTrue: jsonTrue, jsonFalse: jsonFalse, jsonNull: jsonNull,
	"True": jsonTrue, "False": jsonFalse, "None": jsonNull,
}

// controlEscapes holds the short JSON escapes for control characters.
var controlEscapes = map[byte]string{lineFeed: `\n`, carriageReturn: `\r`, tab: `\t`}

// Objects returns every top-level JSON object in text, in order, each as
// valid, compact JSON. Objects nested inside a returned object are not
// returned separately. After an object that cannot be repaired, scanning
// resumes at the next line that starts with a code fence, if any.
func Objects(text string) []string {
	var objs []string
	inFence := false
	for i := 0; i < len(text); {
		n := strings.IndexByte(text[i:], objectOpen)
		if n < 0 {
			break
		}
		start := i + n
		if fenceLines(text, i, start)%2 == 1 {
			inFence = !inFence
		}
		p := &parser{in: text, end: len(text), pos: start, inFence: inFence}
		if p.object(outermost) == ok {
			objs = append(objs, string(p.out))
			i = p.pos
			continue
		}
		i = nextFenceLine(text, start, len(text))
	}
	return objs
}

// nextFenceLine returns where the first line in text[from:to] that starts
// with a code fence begins, or to if there is none.
func nextFenceLine(text string, from, to int) int {
	for i := from; i < to; i++ {
		if isLineBreak(text[i]) && fenceLine(text[i:]) {
			return i + 1
		}
	}
	return to
}

// fenceLines counts the code fences that start a line in text[from:to].
func fenceLines(text string, from, to int) int {
	count := 0
	for i := from; ; i += len(codeFence) {
		n := strings.Index(text[i:to], codeFence)
		if n < 0 {
			return count
		}
		i += n
		if isFenceAt(text, i) {
			count++
		}
	}
}

// isFenceAt reports whether a code fence starts at text[i] and only
// indentation comes before it on its line. Backticks elsewhere are text.
func isFenceAt(text string, i int) bool {
	if !strings.HasPrefix(text[i:], codeFence) {
		return false
	}
	before := strings.TrimRight(text[:i], indentChars)
	return before == "" || isLineBreak(before[len(before)-1])
}

// fenceLine reports whether s, which starts with a line break, continues with
// a line that starts with a code fence. Only such a fence closes a fenced
// block, so backticks inside a line of JSON stay part of it.
func fenceLine(s string) bool {
	s = strings.TrimPrefix(s, string(carriageReturn))
	s = strings.TrimPrefix(s, string(lineFeed))
	return strings.HasPrefix(strings.TrimLeft(s, indentChars), codeFence)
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

func (p *parser) peek() byte { return p.in[p.pos] }

func (p *parser) rest() string { return p.in[p.pos:p.end] }

// emit copies the next n input bytes to the output.
func (p *parser) emit(n int) {
	p.out = append(p.out, p.in[p.pos:p.pos+n]...)
	p.pos += n
}

// atEnd reports whether only whitespace, comments or a code fence remain, so
// an unfinished token there was cut off rather than malformed.
func (p *parser) atEnd() bool {
	pos := p.pos
	p.skipSpace()
	end := p.eof()
	p.pos = pos
	return end
}

// skipSpace skips whitespace and comments. A code fence marks the end of the
// input, so an object truncated inside a fence is closed there.
func (p *parser) skipSpace() {
	for !p.eof() {
		rest := p.rest()
		switch {
		case isFenceAt(p.in, p.pos):
			p.end = p.pos
		case strings.HasPrefix(rest, lineComment):
			p.pos += lineEnd(rest)
		case strings.HasPrefix(rest, blockCommentStart):
			p.skipBlockComment()
		case oneOf(rest[0], spaceChars):
			p.pos++
		default:
			return
		}
	}
}

// skipBlockComment skips a block comment. One left open stops at the next
// code fence line, which then ends the input, or else at the end of input.
func (p *parser) skipBlockComment() {
	for p.pos += len(blockCommentStart); !p.eof(); p.pos++ {
		switch rest := p.rest(); {
		case strings.HasPrefix(rest, blockCommentEnd):
			p.pos += len(blockCommentEnd)
			return
		case isLineBreak(rest[0]) && fenceLine(rest):
			p.pos++
			return
		}
	}
}

// lineEnd returns the index of the first line break in s, or len(s).
func lineEnd(s string) int {
	if n := strings.IndexAny(s, lineBreaks); n >= 0 {
		return n
	}
	return len(s)
}

func (p *parser) object(depth int) result {
	return p.container(depth, objectClose, arrayClose, p.member)
}

func (p *parser) array(depth int) result {
	return p.container(depth, arrayClose, objectClose, p.value)
}

// container parses an object or array whose opening character is at p.pos,
// using elem for each member or element. A mismatched closer most likely means
// this container's closer is missing, so it closes the container without
// being consumed. At the outermost object nothing is left for it to close, so
// the object is rejected rather than cut short.
func (p *parser) container(depth int, closer, mismatched byte, elem func(depth int) result) result {
	if depth > maxDepth {
		return bad
	}
	p.emit(1)
	first := true
	for {
		p.skipSpace()
		if p.eof() {
			break
		}
		switch p.peek() {
		case closer:
			p.pos++
			p.out = append(p.out, closer)
			return ok
		case mismatched:
			if depth == outermost {
				return bad
			}
			p.out = append(p.out, closer)
			return ok
		case comma:
			p.pos++
			continue
		}
		mark := len(p.out)
		if !first {
			p.out = append(p.out, comma)
		}
		switch elem(depth) {
		case incomplete:
			p.out = p.out[:mark]
		case bad:
			return bad
		}
		first = false
	}
	p.out = append(p.out, closer)
	return ok
}

func (p *parser) member(depth int) result {
	if !oneOf(p.peek(), quoteChars) {
		return bad
	}
	if !p.str() {
		return incomplete
	}
	p.skipSpace()
	if p.eof() {
		return incomplete
	}
	if p.peek() != colon {
		return bad
	}
	p.emit(1)
	p.skipSpace()
	if p.eof() {
		return incomplete
	}
	return p.value(depth)
}

func (p *parser) value(depth int) result {
	switch c := p.peek(); {
	case c == objectOpen:
		return p.object(depth + 1)
	case c == arrayOpen:
		return p.array(depth + 1)
	case oneOf(c, quoteChars):
		p.str()
		return ok
	case oneOf(c, numberChars):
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
	p.out = append(p.out, doubleQuote)
	for !p.eof() {
		c := p.peek()
		switch {
		case c == quote:
			p.pos++
			p.out = append(p.out, doubleQuote)
			return true
		case c == backslash:
			if !p.escape(quote) {
				p.pos = p.end
			}
		case p.inFence && isLineBreak(c) && fenceLine(p.rest()):
			p.end = p.pos
		case c == doubleQuote:
			p.pos++
			p.out = append(p.out, escapedQuote...)
		case c < firstPrintable:
			p.pos++
			p.out = appendControl(p.out, c)
		default:
			p.emit(1)
		}
	}
	p.out = append(p.out, doubleQuote)
	return false
}

// escape copies the escape sequence at p.pos in a string quoted by quote. An
// invalid escape keeps its backslash as text. It reports false when the input
// ends mid-escape.
func (p *parser) escape(quote byte) bool {
	rest := p.rest()
	if len(rest) < escapeLen {
		return false
	}
	switch e := rest[1]; {
	case oneOf(e, simpleEscapes):
		p.emit(escapeLen)
	case e == singleQuote && quote == singleQuote:
		p.pos += escapeLen
		p.out = append(p.out, singleQuote)
	case e == unicodeEscape:
		return p.unicode(rest)
	default:
		p.keepBackslash()
	}
	return true
}

// unicode copies the \uXXXX escape at the start of rest. Hex digits cut off
// by the end of the input or a closing fence line are a truncated escape, not
// text, so it reports false for them.
func (p *parser) unicode(rest string) bool {
	hex := rest[escapeLen:min(len(rest), unicodeEscapeLen)]
	n := hexPrefix(hex)
	after := rest[escapeLen+n:]
	switch {
	case n == len(hex) && len(rest) >= unicodeEscapeLen:
		p.emit(unicodeEscapeLen)
	case after == "":
		return false
	case p.inFence && isLineBreak(after[0]) && fenceLine(after):
		p.end = p.pos + escapeLen + n
		return false
	default:
		p.keepBackslash()
	}
	return true
}

// keepBackslash writes the backslash of an invalid escape as text.
func (p *parser) keepBackslash() {
	p.pos++
	p.out = append(p.out, escapedBackslash...)
}

func (p *parser) number() result {
	start := p.pos
	for !p.eof() && oneOf(p.peek(), numberChars) {
		p.pos++
	}
	num := p.in[start:p.pos]
	if num[0] == plus {
		num = num[1:]
	}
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
	if esc, found := controlEscapes[c]; found {
		return append(out, esc...)
	}
	return fmt.Appendf(out, controlEscape, c)
}

// numberPrefix returns the length of the longest prefix of s that is a JSON
// number, or 0 if there is none.
func numberPrefix(s string) int {
	i := 0
	if i < len(s) && s[i] == minus {
		i++
	}
	switch {
	case i < len(s) && s[i] == zero: // JSON forbids leading zeros
		i++
	case i < len(s) && isDigit(s[i]):
		i = digitsEnd(s, i)
	default:
		return 0
	}
	valid := i
	if i < len(s) && s[i] == decimalPoint {
		j := digitsEnd(s, i+1)
		if j == i+1 {
			return valid
		}
		valid, i = j, j
	}
	if i < len(s) && oneOf(s[i], exponentChars) {
		j := i + 1
		if j < len(s) && oneOf(s[j], signChars) {
			j++
		}
		if k := digitsEnd(s, j); k > j {
			valid = k
		}
	}
	return valid
}

func digitsEnd(s string, i int) int {
	for i < len(s) && isDigit(s[i]) {
		i++
	}
	return i
}

func oneOf(c byte, set string) bool { return strings.IndexByte(set, c) >= 0 }

func isDigit(c byte) bool { return oneOf(c, digits) }

func isLineBreak(c byte) bool { return oneOf(c, lineBreaks) }

func isLetter(c byte) bool { return c < utf8.RuneSelf && unicode.IsLetter(rune(c)) }

// hexPrefix returns the length of the hex digits at the start of s.
func hexPrefix(s string) int {
	for i := range len(s) {
		if !oneOf(s[i], hexDigits) {
			return i
		}
	}
	return len(s)
}
