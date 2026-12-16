package demo;

interface Shape {
    double area();
}

public class Cart {
    private final java.util.List<Integer> items;

    public Cart() {
        this.items = new java.util.ArrayList<>();
    }

    public int total() {
        int sum = 0;
        for (int i : items) sum += i;
        return sum;
    }

    static class Item {
        int price() { return 1; }
    }
}
