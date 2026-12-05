package sk.ainet.research.kit

/**
 * A JSON encoder for result records: strings, numbers, booleans, null, lists and maps with
 * string keys. It has no dependency, so it is the same code on every target, and two runs on
 * one target give the same text.
 *
 * Numbers: a `Float` or `Double` is written from the target's own `toString`, normalised in
 * spelling (`2.0` is written `2`, `1.0E-8` is written `1e-8`). Not-a-number and the infinities
 * are not JSON numbers and are written as the strings `"NaN"`, `"Infinity"`, `"-Infinity"`.
 *
 * The digits of one float are NOT the same text on every target. The JVM and Kotlin/Native print
 * the shortest decimal that reads back as the float, and do not always agree on its last digit
 * (`7.450581e-9` and `7.4505806e-9` are the same float). JavaScript has no float type and
 * prints the double the float was widened to (`1.5229979055675358e-8`). Compare records of two
 * targets as numbers, not as text.
 */
public object Json {

    public fun encode(value: Any?): String = buildString { write(value) }

    private fun StringBuilder.write(value: Any?) {
        when (value) {
            null -> append("null")
            is Boolean -> append(value.toString())
            is String -> writeString(value)
            is Float -> writeFloating(value.toDouble(), value.toString())
            is Double -> writeFloating(value, value.toString())
            is Number -> append(value.toString())
            is Map<*, *> -> {
                append('{')
                var first = true
                for ((key, element) in value) {
                    if (!first) append(',')
                    first = false
                    writeString(key as? String ?: error("A JSON object needs string keys, found ${key}"))
                    append(':')
                    write(element)
                }
                append('}')
            }
            is Iterable<*> -> writeList(value.iterator())
            is FloatArray -> writeList(value.iterator())
            is DoubleArray -> writeList(value.iterator())
            is IntArray -> writeList(value.iterator())
            is LongArray -> writeList(value.iterator())
            is Array<*> -> writeList(value.iterator())
            else -> error("No JSON form for ${value::class}")
        }
    }

    private fun StringBuilder.writeList(elements: Iterator<*>) {
        append('[')
        var first = true
        for (element in elements) {
            if (!first) append(',')
            first = false
            write(element)
        }
        append(']')
    }

    /** [text] is the target's own rendering; it differs between targets, so it is normalised. */
    private fun StringBuilder.writeFloating(value: Double, text: String) {
        when {
            value.isNaN() -> append("\"NaN\"")
            value == Double.POSITIVE_INFINITY -> append("\"Infinity\"")
            value == Double.NEGATIVE_INFINITY -> append("\"-Infinity\"")
            else -> append(normaliseNumber(text))
        }
    }

    /**
     * One spelling for a number on every target: lower-case exponent without a plus sign, no
     * trailing `.0`. The JVM writes `1.0E-8` and `2.0`, JavaScript `1e-8` and `2`.
     */
    internal fun normaliseNumber(text: String): String {
        val lower = text.lowercase().replace("e+", "e")
        val exponentAt = lower.indexOf('e')
        val mantissa = if (exponentAt < 0) lower else lower.substring(0, exponentAt)
        val exponent = if (exponentAt < 0) "" else lower.substring(exponentAt)
        val trimmed = if ('.' in mantissa) mantissa.trimEnd('0').trimEnd('.') else mantissa
        return (if (trimmed == "-0" || trimmed.isEmpty()) "0" else trimmed) + exponent
    }

    private fun StringBuilder.writeString(value: String) {
        append('"')
        for (c in value) {
            when (c) {
                '"' -> append("\\\"")
                '\\' -> append("\\\\")
                '\n' -> append("\\n")
                '\r' -> append("\\r")
                '\t' -> append("\\t")
                else -> if (c < ' ') append("\\u").append(c.code.toString(16).padStart(4, '0')) else append(c)
            }
        }
        append('"')
    }
}
