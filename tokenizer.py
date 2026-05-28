class Tokenizer:

    def __init__(self):

        chars = "abcdefghijklmnopqrstuvwxyz '"

        self.pad_token = "<pad>"

        self.start_token = "<start>"

        self.end_token = "<end>"

        self.vocab = [
            self.pad_token,
            self.start_token,
            self.end_token
        ] + list(chars)

        self.char2idx = {
            ch: idx
            for idx, ch in enumerate(self.vocab)
        }

        self.idx2char = {
            idx: ch
            for ch, idx in self.char2idx.items()
        }

        self.pad_id = self.char2idx[self.pad_token]

        self.start_id = self.char2idx[self.start_token]

        self.end_id = self.char2idx[self.end_token]

    def encode(self, text):

        text = text.lower()

        tokens = []

        for ch in text:

            if ch in self.char2idx:

                tokens.append(
                    self.char2idx[ch]
                )

        return tokens

    def decode(self, tokens):

        result = []

        for token in tokens:

            if token in [
                self.pad_id,
                self.start_id,
                self.end_id
            ]:
                continue

            result.append(
                self.idx2char[token]
            )

        return ''.join(result)