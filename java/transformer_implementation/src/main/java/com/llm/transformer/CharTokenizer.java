package com.llm.transformer;

import java.io.*;
import java.util.*;

/**
 * Simple character-level tokenizer.
 * Converts text to token IDs and vice versa.
 */
public class CharTokenizer {
    private Map<Character, Integer> charToId;
    private Map<Integer, Character> idToChar;
    private int vocabSize;

    public CharTokenizer() {
        this.charToId = new HashMap<>();
        this.idToChar = new HashMap<>();
        this.vocabSize = 0;
    }

    /**
     * Build vocabulary from text.
     * @param text Training text
     */
    public void buildVocab(String text) {
        // Get unique characters
        Set<Character> uniqueChars = new TreeSet<>();
        for (char c : text.toCharArray()) {
            uniqueChars.add(c);
        }

        // Assign IDs
        int id = 0;
        for (char c : uniqueChars) {
            charToId.put(c, id);
            idToChar.put(id, c);
            id++;
        }

        vocabSize = id;
        System.out.println("Built vocabulary with " + vocabSize + " characters");
    }

    /**
     * Encode text to token IDs.
     * @param text Text to encode
     * @return List of token IDs
     */
    public List<Integer> encode(String text) {
        List<Integer> ids = new ArrayList<>();
        for (char c : text.toCharArray()) {
            Integer id = charToId.get(c);
            if (id != null) {
                ids.add(id);
            }
        }
        return ids;
    }

    /**
     * Decode token IDs to text.
     * @param ids List of token IDs
     * @return Decoded text
     */
    public String decode(List<Integer> ids) {
        StringBuilder text = new StringBuilder();
        for (int id : ids) {
            Character c = idToChar.get(id);
            if (c != null) {
                text.append(c);
            }
        }
        return text.toString();
    }

    /**
     * Get vocabulary size.
     * @return Vocabulary size
     */
    public int getVocabSize() {
        return vocabSize;
    }

    /**
     * Save tokenizer to file.
     * @param filepath File path
     * @throws IOException If file cannot be written
     */
    public void save(String filepath) throws IOException {
        try (BufferedWriter writer = new BufferedWriter(new FileWriter(filepath))) {
            for (Map.Entry<Character, Integer> entry : charToId.entrySet()) {
                writer.write(entry.getKey() + " " + entry.getValue());
                writer.newLine();
            }
        }
    }

    /**
     * Load tokenizer from file.
     * @param filepath File path
     * @throws IOException If file cannot be read
     */
    public void load(String filepath) throws IOException {
        charToId.clear();
        idToChar.clear();

        try (BufferedReader reader = new BufferedReader(new FileReader(filepath))) {
            String line;
            while ((line = reader.readLine()) != null) {
                String[] parts = line.split(" ");
                if (parts.length == 2) {
                    char c = parts[0].charAt(0);
                    int id = Integer.parseInt(parts[1]);
                    charToId.put(c, id);
                    idToChar.put(id, c);
                }
            }
        }

        vocabSize = charToId.size();
    }
}
