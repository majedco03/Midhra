module Shop
  class Cart
    def initialize
      @items = []
    end

    def total
      @items.sum
    end

    def self.empty
      new
    end
  end
end

def add(a, b)
  a + b
end
