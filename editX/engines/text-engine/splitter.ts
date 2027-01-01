/**
 * Core Text Engine — Granularity Splitter (Emoji/Grapheme-Safe + Inline Span Tags)
 */

import type { RawUnit, SplitGranularity, TextTransform } from './types';

/** Splits text into user-perceived graphemes (emoji/ZWJ/accent-safe) */
export function splitGraphemes(text: string): string[] {
  if (typeof Intl !== 'undefined' && 'Segmenter' in Intl) {
    const seg = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
    return Array.from(seg.segment(text), (s) => s.segment);
  }
  return Array.from(text);
}

/** Applies CSS-equivalent text transform to a unit string */
export function applyTextTransform(text: string, transform: TextTransform): string {
  switch (transform) {
    case 'uppercase':
      return text.toUpperCase();
    case 'lowercase':
      return text.toLowerCase();
    case 'capitalize':
      return text.replace(/\b\w/g, (ch) => ch.toUpperCase());
    default:
      return text;
  }
}

/** Parses inline **highlight** and {tag}...{/tag} markers into tagged segments */
export function parseInlineSpans(line: string): Array<{ text: string; tag?: string }> {
  const result: Array<{ text: string; tag?: string }> = [];
  const regex = /(\*\*([^*]+)\*\*|\{([a-zA-Z0-9_-]+)\}(.*?)\{\/\3\})/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      result.push({ text: line.slice(lastIndex, match.index) });
    }
    if (match[2] !== undefined) {
      result.push({ text: match[2], tag: 'highlight' });
    } else if (match[3] !== undefined && match[4] !== undefined) {
      result.push({ text: match[4], tag: match[3] });
    }
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < line.length) {
    result.push({ text: line.slice(lastIndex) });
  }
  return result.length > 0 ? result : [{ text: line }];
}

export function splitTextToUnits(text: string, granularity: SplitGranularity): RawUnit[] {
  const lines = text.split('\n');
  const units: RawUnit[] = [];
  let globalWordIdx = 0;

  if (granularity === 'block') {
    const clean = lines
      .map((l) => l.replace(/\*\*|\{[a-zA-Z0-9_-]+\}|\{\/[a-zA-Z0-9_-]+\}/g, ''))
      .join('\n');
    return [{ text: clean, lineIndex: 0, wordIndex: 0 }];
  }

  lines.forEach((rawLine, lineIndex) => {
    const segments = parseInlineSpans(rawLine);

    if (granularity === 'line') {
      const cleanLine = segments.map((s) => s.text).join('');
      units.push({ text: cleanLine, lineIndex, wordIndex: globalWordIdx++ });
      return;
    }

    if (granularity === 'span') {
      segments.forEach((seg) => {
        if (!seg.text) return;
        units.push({ text: seg.text, lineIndex, wordIndex: globalWordIdx++, tag: seg.tag });
      });
      return;
    }

    segments.forEach((seg) => {
      const words = seg.text.split(/(\s+)/).filter((part) => part.length > 0);
      words.forEach((part) => {
        if (/^\s+$/.test(part)) return;
        const currentWordIdx = globalWordIdx++;
        if (granularity === 'word') {
          units.push({ text: part, lineIndex, wordIndex: currentWordIdx, tag: seg.tag });
        } else {
          const chars = splitGraphemes(part);
          chars.forEach((ch) => {
            units.push({ text: ch, lineIndex, wordIndex: currentWordIdx, tag: seg.tag });
          });
        }
      });
    });
  });

  return units;
}
