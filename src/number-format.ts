export function formatEightDecimalNumber(value: number): string {
  if (value === Number.NEGATIVE_INFINITY) return '−∞';
  if (value === Number.POSITIVE_INFINITY) return '∞';
  if (Number.isNaN(value)) return 'NaN';
  return value.toFixed(8);
}
