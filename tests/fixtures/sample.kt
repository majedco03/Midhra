class Cart {
    constructor(size: Int) {
    }

    fun total(): Int {
        return 0
    }
}

object Registry {
    fun lookup(key: String) = key
}

interface Shape {
    fun area(): Double
}

fun add(a: Int, b: Int): Int = a + b
