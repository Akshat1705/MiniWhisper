class Tokenizer:

    def __init__(self):

        chars = "abcdefghijklmnopqrstuvwxyz '"

        self.blank = "<blank>"

        self.vocab = [self.blank] + list(chars)

        self.char2idx = {
            ch: idx for idx, ch in enumerate(self.vocab)
        }

        self.idx2char = {
            idx: ch for ch, idx in self.char2idx.items()
        }

    def encode(self, text):

        text = text.lower()

        return [
            self.char2idx[ch]
            for ch in text
            if ch in self.char2idx
        ]

    def decode(self, tokens):

        result = []

        prev = None

        for token in tokens:

            if token != 0 and token != prev:

                result.append(
                    self.idx2char[token]
                )

            prev = token

        return ''.join(result)