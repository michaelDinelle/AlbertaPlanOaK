export const bitsPerByte = (reward: number, bytes: number) => -reward / bytes;

export function formatBytePerplexity(bits: number) {
  const value = 2 ** bits;
  return value >= 100000 ? value.toExponential(3) : value.toFixed(value < 10 ? 4 : 2);
}
