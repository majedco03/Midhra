namespace Shop
{
    interface IShape { double Area(); }

    public class Cart
    {
        public Cart() { }

        public int Total()
        {
            int Helper(int x) { return x; }
            return Helper(0);
        }

        public int Count() => 0;
    }
}
