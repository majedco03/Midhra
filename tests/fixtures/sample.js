function add(a, b) {
  return a + b;
}

const multiply = (a, b) => a * b;

const utils = {
  negate: function (x) { return -x; },
};

class Cart {
  constructor() { this.items = []; }
  total() {
    return this.items.reduce((s, i) => s + i.price, 0);
  }
}

module.exports.subtract = function (a, b) { return a - b; };
