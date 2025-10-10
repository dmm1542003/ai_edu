/**
 * Simple Tokenizers
 *
 * For educational purposes - simple implementations of:
 * - Character-level tokenizer
 * - Word-level tokenizer (whitespace split)
 */

/**
 * Character-Level Tokenizer
 *
 * Maps each character to a unique ID
 */
export class CharTokenizer {
  private charToId: Map<string, number>;
  private idToChar: Map<number, string>;
  public vocabSize: number;

  constructor() {
    this.charToId = new Map();
    this.idToChar = new Map();
    this.vocabSize = 0;
  }

  /**
   * Build vocabulary from text
   */
  train(text: string): void {
    const chars = Array.from(new Set(text));

    this.charToId.clear();
    this.idToChar.clear();

    // Reserve 0 for padding, 1 for unknown
    this.charToId.set('<PAD>', 0);
    this.charToId.set('<UNK>', 1);
    this.idToChar.set(0, '<PAD>');
    this.idToChar.set(1, '<UNK>');

    let id = 2;
    for (const char of chars) {
      if (!this.charToId.has(char)) {
        this.charToId.set(char, id);
        this.idToChar.set(id, char);
        id++;
      }
    }

    this.vocabSize = id;
  }

  /**
   * Encode text to token IDs
   */
  encode(text: string): number[] {
    const ids: number[] = [];

    for (const char of text) {
      const id = this.charToId.get(char);
      ids.push(id !== undefined ? id : 1); // 1 = <UNK>
    }

    return ids;
  }

  /**
   * Decode token IDs to text
   */
  decode(ids: number[]): string {
    let text = '';

    for (const id of ids) {
      const char = this.idToChar.get(id);
      if (char && char !== '<PAD>' && char !== '<UNK>') {
        text += char;
      }
    }

    return text;
  }

  /**
   * Get vocabulary
   */
  getVocab(): string[] {
    return Array.from(this.charToId.keys());
  }
}

/**
 * Word-Level Tokenizer (simple whitespace split)
 */
export class WordTokenizer {
  private wordToId: Map<string, number>;
  private idToWord: Map<number, string>;
  public vocabSize: number;

  constructor() {
    this.wordToId = new Map();
    this.idToWord = new Map();
    this.vocabSize = 0;
  }

  /**
   * Build vocabulary from text
   */
  train(text: string, maxVocabSize = 10000): void {
    // Split into words
    const words = text.toLowerCase().split(/\s+/);

    // Count frequencies
    const freqs = new Map<string, number>();
    for (const word of words) {
      if (word) {
        freqs.set(word, (freqs.get(word) || 0) + 1);
      }
    }

    // Sort by frequency
    const sorted = Array.from(freqs.entries()).sort((a, b) => b[1] - a[1]);

    // Build vocabulary
    this.wordToId.clear();
    this.idToWord.clear();

    this.wordToId.set('<PAD>', 0);
    this.wordToId.set('<UNK>', 1);
    this.idToWord.set(0, '<PAD>');
    this.idToWord.set(1, '<UNK>');

    let id = 2;
    for (const [word, _] of sorted.slice(0, maxVocabSize - 2)) {
      this.wordToId.set(word, id);
      this.idToWord.set(id, word);
      id++;
    }

    this.vocabSize = id;
  }

  /**
   * Encode text to token IDs
   */
  encode(text: string): number[] {
    const words = text.toLowerCase().split(/\s+/);
    const ids: number[] = [];

    for (const word of words) {
      if (word) {
        const id = this.wordToId.get(word);
        ids.push(id !== undefined ? id : 1); // 1 = <UNK>
      }
    }

    return ids;
  }

  /**
   * Decode token IDs to text
   */
  decode(ids: number[]): string {
    const words: string[] = [];

    for (const id of ids) {
      const word = this.idToWord.get(id);
      if (word && word !== '<PAD>' && word !== '<UNK>') {
        words.push(word);
      }
    }

    return words.join(' ');
  }

  /**
   * Get vocabulary
   */
  getVocab(): string[] {
    return Array.from(this.wordToId.keys());
  }
}
