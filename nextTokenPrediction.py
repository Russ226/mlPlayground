import models
import json
from textTokenizerDAL import TextTokenizerDAL

config_path = "C:/Users/russ2/Desktop/config.json"
config = {}
with open(config_path) as f:
        config = json.load(f)

dal = TextTokenizerDAL(config)

EOF = 99999999

bookIds = [1,2,3,4]


def decodeStream(s):
    ret_item = []
    
    for id in s:
        v = dal.getVocabByID(id)
        
        if v is not None:        
            for w in v:
                ret_item.append(w.word)
    
    return ret_item

def getBookToken(bookid):
    book_tokens = dal.getAllVocabBook(bookid)
    if book_tokens is not None:
        book_tokens.append(EOF)
        return book_tokens
    return []

def createCorpus():
    corpus = []
    
    for id in bookIds:
        # print(id)
        book = getBookToken(id)
        corpus = corpus + book
    
    return corpus

def genInputTargetPairs(sampleSize, corpus):
    sample = corpus[:sampleSize]
    context_size = 4
    
    x = sample[:context_size]
    y = sample[1:context_size+1]
    
    for i in range(1, context_size+1):
        context = sample[:i]
        desired = [sample[i]]
        
        print(decodeStream(context), "-------->", decodeStream(desired))
                
def main():
    corpus = createCorpus()
    genInputTargetPairs(50, corpus)


if __name__ == "__main__":
    main()