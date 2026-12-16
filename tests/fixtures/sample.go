package demo

type Cart struct{ items []int }

func Add(a, b int) int {
	return a + b
}

func (c *Cart) Total() int {
	sum := 0
	for _, i := range c.items {
		sum += i
	}
	return sum
}

func (c Cart) Len() int { return len(c.items) }
