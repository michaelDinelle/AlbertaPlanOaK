const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
export const hex = (n: number) => n.toString(16).padStart(2, '0').toUpperCase();

export function escapedByte(b: number): string {
  if (b === 10) return '\\n';
  if (b === 13) return '\\r';
  if (b === 9) return '\\t';
  if (b === 92) return '\\\\';
  return b >= 32 && b <= 126 ? String.fromCharCode(b) : '\\x' + hex(b);
}

export function byteLabel(b: number): string {
  return b === 32 ? '␣' : escapedByte(b);
}

export function readable(bytes: Uint8Array) {
  let text = '', last = '';
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    if (b < 128) {
      last = b === 10 || (b >= 32 && b <= 126) ? String.fromCharCode(b) : escapedByte(b);
    } else {
      last = escapedByte(b);
      const size = b >= 0xc2 && b <= 0xf4 ? b < 0xe0 ? 2 : b < 0xf0 ? 3 : 4 : 0;
      if (size && i + size <= bytes.length) {
        try {
          const symbol = utf8.decode(bytes.subarray(i, i + size));
          if (!/[\p{Cc}\p{Bidi_Control}]/u.test(symbol)) {
            last = symbol;
            i += size - 1;
          }
        } catch {}
      }
    }
    text += last;
  }
  return { text, last };
}
