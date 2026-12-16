class Cart {
    init() {}

    func total() -> Int {
        return 0
    }
}

protocol Shape {
    func area() -> Double
}

struct Point {
    func length() -> Double { return 0 }
}

func add(_ a: Int, _ b: Int) -> Int {
    return a + b
}
