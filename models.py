class BookWordOrder:
    def __init__(self, word, order, bookId):
        self.word = word
        self.order = order
        self.bookId = bookId
        
    def __repr__(self):
        return f"BookWordOrder('{self.word}', {self.bookId}, {self.order})"

class Token:
    def __init__(self, token, id):
        self.token = token
        self.id = id
    def __repr__(self):
        return f"Token('{self.token}', {self.id})"

class DbToken:
    def __init__(self, tokenId, wordOrder, vocabId, morphemeId, bookId):
        self.tokenId = tokenId
        self.wordOrder = wordOrder
        self.vocabId = vocabId
        self.morphemeId = morphemeId
        self.bookId = bookId
    def __repr__(self):
        return f"DbToken('{self.tokenId}', {self.wordOrder}, {self.vocabId}, {self.morphemeId}, {self.bookId})"
class Vocabulary:
    def __init__(self, word, id):
        self.word = word
        self.id = id
    def __repr__(self):
        return f"Vocabulary('{self.word}', {self.id})"

class Morpheme:
    def __init__(self, morpheme, id):
        self.morpheme = morpheme
        self.id = id
    def __repr__(self):
        return f"Morpheme('{self.morpheme}', {self.id})"