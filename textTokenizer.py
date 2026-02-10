import re, pymupdf, json
import models, textTokenizerDAL



    

    
def extractWords(pathName, bookId):
    words = []
    order = 0 
    with pymupdf.open(pathName) as doc:
        for page in doc:
            for word in page.get_text_words():
                words.append(models.BookWordOrder(word[4], order, bookId))
                order =+ 1
     
    return words

def wordToMorpheme(word):
    if len(word) % 2 == 1:
        word += "\0"
    return re.findall("..", word)    
    

def processBook(config, pathname, author, book):
    dal = textTokenizerDAL.TextTokenizerDAL(config)
    
    authorid = dal.insertAuthor(author)
    
    if authorid is None:
        return "Failed to insert author"
    
    bookid = dal.insertBook(book)
    
    if bookid is None:
        return "Failed to insert book"
    
    if dal.insertBookAuthorLink(authorid, bookid) is None:
        return "Failed to link book to author"
    
    words = extractWords(pathname, bookid)
    
    for word in words:
        wordid = dal.insertVocabulary(word.word)
        
        if wordid is None:
            print(f"Failed to process {book} and {word}")
            
        morphemes = wordToMorpheme(word.word)
        for m in morphemes:
            morphemeId = dal.insertMorpheme(m)
            
            if morphemeId is None:
                print(f"failed to insert morpheme for book {book}, {word}, {m}")
                break
            
            if dal.insertToken(bookid, morphemeId.id, wordid.id, word.order) is None:
                print(f"failed to insert oken for {book} {word} {m}")
                
            

def main():
    config_path = "C:/Users/russ2/Desktop/config.json"
    
    author_name = "Jason M. O\'Kane"
    book_name = "A Gentle Introduction to ROS"
    book_path = "d:/des_books/A Gentle Introduction to ROS.pdf"
    
    try:
        with open(config_path) as f:
            config = json.load(f)
            processBook(config, book_path, author_name, book_name)
    except Exception as e:
        print(e) 
   
        


if __name__ == "__main__":
   main()
