import re, pymupdf, json, multiprocessing
import models, textTokenizerDAL, cache

#todo create a in memory cache for morphemes to reduce db calls
  
def extractWords(pathName, bookId):
    words = []
    order = 0 
    with pymupdf.open(pathName) as doc:
        for page in doc:
            for word in page.get_text_words():
                words.append(models.BookWordOrder(word[4], order, bookId))
                order += 1
     
    return words

def wordToMorpheme(word):
    if len(word) % 2 == 1:
        word += "\0"
    return re.findall("..", word)    
    

def processBook(config, pathname, authors, book):
    dal = textTokenizerDAL.TextTokenizerDAL(config)
    MorphVocabcache = cache.Cache(textTokenizerDAL.CacheDAL(config))
    
    bookid = None
    if isinstance(book, str):
        bookid = dal.insertBook(book)
        
    bookid = book
    
    if bookid is None:
        return "Failed to insert book"
    
    for author in authors:
        authorid = None
        if isinstance(author, str):
            authorid = dal.insertAuthor(author)

        authorid = author
        if authorid is None:
            return "Failed to insert author"
        
        if isinstance(book, str) and  isinstance(author, str):
            if dal.insertBookAuthorLink(authorid, bookid) is None:
                return "Failed to link book to author"
        
    words = extractWords(pathname, bookid)
    
    for word in words:
        wordid = MorphVocabcache.getVocabId(word.word)
        
        if wordid is None:
            print(f"Failed to process {book} and {word}")
            
        morphemes = wordToMorpheme(word.word)
        for m in morphemes:
            morphemeId = MorphVocabcache.getMorphemeId(m)
            
            if morphemeId is None:
                print(f"failed to insert morpheme for book {book}, {word}, {m}")
                break
            
            if dal.insertToken(bookid, morphemeId, wordid, word.order) is None:
                print(f"failed to insert oken for {book} {word} with id {wordid} {m} with id {morphemeId}")
                


            

def main():
    config_path = "C:/Users/russ2/Desktop/config.json"
    
    author_name1 = "Simon Dovey"
    book_name1 = "Eye of the Chickenhawk"
    book_path1 = "d:/Books/Simon Dovey - Eye of the Chickenhawk (2023, Thehotstar) - libgen.li.pdf"
    
    author_name2 = "Aleksei I. Miller"
    book_name2 = "The Ukrainian Question The Russian Empire and Nationalism in the Nineteenth"
    book_path2 = "d:/Books/Aleksei I. Miller - The Ukrainian Question The Russian Empire and Nationalism in the Nineteenth.pdf"
    
    author_name3 = "Richard White"
    book_name3 = "The Republic for Which It Stands_ The United States during Reconstruction and the Gilded Age, 1865-1896"
    book_path3 = "d:/Books/Richard White - The Republic for Which It Stands_ The United States during Reconstruction and the Gilded Age, 1865-1896.pdf"
    
    author_name41 = "Anant Agrwal"
    author_name42 = "Jeffrey H. Lang"
    book_name4 = "Foundations of Analog and Digital Electronic Circuits"
    book_path4 = "d:/des_books/Agarwal and Lang (2005) Foundations of Analog and Digital.pdf"
    try:
        with open(config_path) as f:
            config = json.load(f)
            args = [
                # (config, book_path1,[author_name1], book_name1),
                (config, book_path2, [4], 2),
                (config, book_path3, [1], 1)
                # (config, book_path4, [author_name41, author_name42], book_name4)
            ]
            with multiprocessing.Pool(processes=2) as p:
                 p.starmap(processBook, args)
       
                
    except Exception as e:
        print(e) 
   
        


if __name__ == "__main__":
    config_path = "C:/Users/russ2/Desktop/config.json"
    # with open(config_path) as f:
    #     config = json.load(f)
    #     dal = textTokenizerDAL.CacheDAL(config)
    #     cache = cache.Cache(dal)
    #     print(cache.getMorphemeId("fo"))
    
    main()
    
    