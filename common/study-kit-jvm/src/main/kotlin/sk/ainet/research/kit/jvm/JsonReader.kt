package sk.ainet.research.kit.jvm

import sk.ainet.research.kit.ResultRecord

/**
 * Reads what `Json.encode` of the study kit writes: objects as `LinkedHashMap<String, Any?>`,
 * arrays as `List<Any?>`, strings, `true`, `false`, `null`, and numbers as `Long` when they are
 * written without a fraction or exponent and fit, else as `Double`.
 *
 * It exists to read the records that the tests of the other targets print.
 */
public object JsonReader {

    public fun parse(text: String): Any? {
        val reader = Reader(text)
        val value = reader.value()
        reader.skipSpace()
        require(reader.at == text.length) { "Unexpected text after the JSON value at ${reader.at}: '${text.drop(reader.at).take(20)}'" }
        return value
    }

    /** A line of a result file as a record: the identifying fields, and every other field as a value. */
    public fun record(line: String): ResultRecord {
        @Suppress("UNCHECKED_CAST")
        val fields = parse(line) as? Map<String, Any?> ?: error("A record is a JSON object: $line")
        fun text(name: String) = fields[name] as? String ?: error("A record needs the text field '$name': $line")
        val identifying = setOf("experiment", "case", "target", "floatType", "seed")
        return ResultRecord(
            experiment = text("experiment"),
            case = text("case"),
            target = text("target"),
            floatType = text("floatType"),
            seed = (fields["seed"] as? Number)?.toLong(),
            values = fields.filterKeys { it !in identifying },
        )
    }

    private class Reader(private val text: String) {
        var at = 0

        fun skipSpace() {
            while (at < text.length && text[at].isWhitespace()) at++
        }

        fun value(): Any? {
            skipSpace()
            require(at < text.length) { "The JSON text ends where a value is expected" }
            return when (val c = text[at]) {
                '{' -> obj()
                '[' -> array()
                '"' -> string()
                't' -> word("true", true)
                'f' -> word("false", false)
                'n' -> word("null", null)
                else -> if (c == '-' || c.isDigit()) number() else error("Unexpected '$c' at $at")
            }
        }

        private fun word(word: String, value: Any?): Any? {
            require(text.startsWith(word, at)) { "Expected '$word' at $at" }
            at += word.length
            return value
        }

        private fun obj(): Map<String, Any?> {
            val result = LinkedHashMap<String, Any?>()
            at++
            skipSpace()
            if (text[at] == '}') { at++; return result }
            while (true) {
                skipSpace()
                val key = string()
                skipSpace()
                require(text[at] == ':') { "Expected ':' at $at" }
                at++
                result[key] = value()
                skipSpace()
                when (text[at++]) {
                    ',' -> continue
                    '}' -> return result
                    else -> error("Expected ',' or '}' at ${at - 1}")
                }
            }
        }

        private fun array(): List<Any?> {
            val result = ArrayList<Any?>()
            at++
            skipSpace()
            if (text[at] == ']') { at++; return result }
            while (true) {
                result += value()
                skipSpace()
                when (text[at++]) {
                    ',' -> continue
                    ']' -> return result
                    else -> error("Expected ',' or ']' at ${at - 1}")
                }
            }
        }

        private fun string(): String {
            require(text[at] == '"') { "Expected a string at $at" }
            at++
            val out = StringBuilder()
            while (true) {
                when (val c = text[at++]) {
                    '"' -> return out.toString()
                    '\\' -> when (val e = text[at++]) {
                        'n' -> out.append('\n')
                        'r' -> out.append('\r')
                        't' -> out.append('\t')
                        'u' -> { out.append(text.substring(at, at + 4).toInt(16).toChar()); at += 4 }
                        else -> out.append(e)
                    }
                    else -> out.append(c)
                }
            }
        }

        private fun number(): Number {
            val start = at
            while (at < text.length && (text[at].isDigit() || text[at] in "+-.eE")) at++
            val token = text.substring(start, at)
            return if (token.none { it in ".eE" }) token.toLongOrNull() ?: token.toDouble() else token.toDouble()
        }
    }
}
