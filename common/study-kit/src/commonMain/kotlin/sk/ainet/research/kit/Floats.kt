package sk.ainet.research.kit

/**
 * The bit patterns of float32 values. A record stores them beside the values, because a float
 * has no single text: the JVM, Kotlin/Native and JavaScript print the same float32 differently,
 * and the bits are the same everywhere.
 */
public fun FloatArray.bits(): IntArray = IntArray(size) { this[it].toRawBits() }

/** The float32 values of bit patterns, the inverse of [bits]. */
public fun IntArray.floats(): FloatArray = FloatArray(size) { Float.fromBits(this[it]) }
