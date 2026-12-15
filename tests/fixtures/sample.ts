export function add(a: number, b: number): number {
  return a + b;
}

interface Shape {
  area(): number;
}

abstract class Base {
  abstract name(): string;
  describe(): string { return this.name(); }
}

export const double = (x: number): number => x * 2;

namespace Geometry {
  export function circleArea(r: number): number { return Math.PI * r * r; }
}

function overloaded(x: string): string;
function overloaded(x: any) { return x; }
