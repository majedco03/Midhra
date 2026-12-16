<?php
namespace Shop;

interface Shape { public function area(); }

class Cart {
    public function __construct() { $this->items = []; }
    public function total() { return array_sum($this->items); }
}

function add($a, $b) {
    return $a + $b;
}
