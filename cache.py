from textTokenizerDAL import CacheDAL

class Cache:
    def __init__(self, cacheDAL: CacheDAL):
        self.textTokenizerDAL = cacheDAL
        vocabs = cacheDAL.getAllVocabs()
        if vocabs is None:
            raise Exception("failed to create vocab cache")
        
        self.vocabs = {vocab.word: vocab.id for vocab in vocabs}
        
        morphemes = cacheDAL.getAllMorphemes()
        
        self.morphemes = {morpheme.morpheme: morpheme.id for morpheme in morphemes}
        
    def getVocabId(self, vocab):
        if vocab in self.vocabs:
            return self.vocabs[vocab]
        
        new_vocab = self.textTokenizerDAL.insertVocabulary(vocab)
        self.vocabs[vocab] = new_vocab.id
        
        return new_vocab.id
    
    def getMorphemeId(self, morpheme):
        if morpheme in self.morphemes:
            return self.morphemes[morpheme]

        new_morpheme = self.textTokenizerDAL.insertMorpheme(morpheme)
        self.morphemes[morpheme] = new_morpheme.id
        
        return new_morpheme.id