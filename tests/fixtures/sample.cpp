namespace shop {

class Cart {
public:
    Cart() {}
    int total() const { return 0; }
    int count() const;
};

int Cart::count() const {
    return 0;
}

int add(int a, int b) { return a + b; }

}  // namespace shop

int& ref(int& x) { return x; }
