/**
 * Layer 4 Rules — International Script Detection, RTL Direction & Fallback Font Chains
 */

export type ScriptFamily = 'latin' | 'rtl' | 'devanagari' | 'tamil' | 'cjk';

export interface ShapingProfile {
  script: ScriptFamily;
  direction: 'ltr' | 'rtl';
  fontFamilyChain: string;
  /** Disable letter-spacing for joined/cursive/abugida scripts to avoid broken ligatures */
  disableLetterSpacing: boolean;
}

const RTL_REGEX = /[\u0590-\u08FF\uFB1D-\uFDFD\uFE70-\uFEFC]/;
const DEVANAGARI_REGEX = /[\u0900-\u097F]/;
const TAMIL_REGEX = /[\u0B80-\u0BFF]/;
const CJK_REGEX = /[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]/;

const FALLBACK_CHAINS: Record<ScriptFamily, string> = {
  latin: "'Inter Display', 'Inter', system-ui, sans-serif",
  rtl: "'Noto Sans Arabic', 'Noto Sans Hebrew', 'Arial', sans-serif",
  devanagari: "'Noto Sans Devanagari', 'Kohinoor Devanagari', sans-serif",
  tamil: "'Noto Sans Tamil', 'Latha', sans-serif",
  cjk: "'Noto Sans CJK SC', 'Noto Sans CJK JP', 'Noto Sans CJK KR', sans-serif",
};

/** Detects dominant script, writing direction, and safe fallback font chain */
export function resolveShapingProfile(text: string): ShapingProfile {
  if (RTL_REGEX.test(text)) {
    return {
      script: 'rtl',
      direction: 'rtl',
      fontFamilyChain: FALLBACK_CHAINS.rtl,
      disableLetterSpacing: true,
    };
  }
  if (DEVANAGARI_REGEX.test(text)) {
    return {
      script: 'devanagari',
      direction: 'ltr',
      fontFamilyChain: FALLBACK_CHAINS.devanagari,
      disableLetterSpacing: true,
    };
  }
  if (TAMIL_REGEX.test(text)) {
    return {
      script: 'tamil',
      direction: 'ltr',
      fontFamilyChain: FALLBACK_CHAINS.tamil,
      disableLetterSpacing: true,
    };
  }
  if (CJK_REGEX.test(text)) {
    return {
      script: 'cjk',
      direction: 'ltr',
      fontFamilyChain: FALLBACK_CHAINS.cjk,
      disableLetterSpacing: false,
    };
  }
  return {
    script: 'latin',
    direction: 'ltr',
    fontFamilyChain: FALLBACK_CHAINS.latin,
    disableLetterSpacing: false,
  };
}
