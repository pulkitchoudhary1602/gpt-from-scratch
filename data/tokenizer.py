from pathlib import Path

DATA_PATH = Path(__file__).parent / "input.txt"

text = DATA_PATH.read_text(encoding="utf-8")

chars = sorted(set(text))
vocab_size = len(chars)

# Character -> Integer
stoi = {ch: i for i, ch in enumerate(chars)}

# Integer -> Character
itos = {i: ch for i, ch in enumerate(chars)}

def encode(text: str):
    """
    Convert text into a list of token IDs.
    """
    return [stoi[ch] for ch in text]

def decode(tokens):
    """
    Convert a list of token IDs back into text.
    """
    return "".join(itos[token] for token in tokens)


if __name__ == "__main__":

    print(f"Vocabulary Size : {vocab_size}")

    sample = "Hello"

    encoded = encode(sample)
    decoded = decode(encoded)

    print(f"Original : {sample}")
    print(f"Encoded  : {encoded}")
    print(f"Decoded  : {decoded}")