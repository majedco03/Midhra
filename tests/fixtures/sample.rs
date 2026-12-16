fn add(a: i32, b: i32) -> i32 {
    a + b
}

struct Cart { items: Vec<i32> }

impl Cart {
    fn new() -> Self { Cart { items: vec![] } }
    fn total(&self) -> i32 { self.items.iter().sum() }
}

trait Shape {
    fn area(&self) -> f64;
    fn describe(&self) -> String { format!("{}", self.area()) }
}

mod util {
    pub fn negate(x: i32) -> i32 { -x }
}
