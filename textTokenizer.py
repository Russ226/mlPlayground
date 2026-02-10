import re, pymupdf, random, json, traceback
from mysql.connector import (connection, errorcode, Error as mySQLError)

MAX_ID = 16581375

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
class Morpheme:
    def __init__(self, morpheme, id):
        self.morpheme = morpheme
        self.id = id
    def __repr__(self):
        return f"Morpheme('{self.morpheme}', {self.id})"
    
class textTokinzerDAL:
    def __init__(self, config):
        self.config = config
        
    def insertAuthor(self, name):
        if len(name) < 1:
            return None
        
        proc = "author_ins"

        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor() as cursor:
                    cursor.callproc(proc, [name])
                    results  = cursor.stored_results()
                    conn.commit()
                    for result in results:
                        r = result.fetchall()
                        return r[0][0]
                    
                
        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        return None
    
    def insertBook(self, title):
        if len(title) < 1:
            return None
        
        proc = "book_ins"

        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor() as cursor:
                    cursor.callproc(proc, [title])
                    results  = cursor.stored_results()
                    conn.commit()
                    for result in results:
                        r = result.fetchall()
                        return r[0][0]
                    
                
        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        return None
    
    def insertBookAuthorLink(self, authorId, bookId):
        if len(bookId) < 1 or len(authorId) < 1:
            return None
        
        proc = "book_author_link_ins"

        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor() as cursor:
                    cursor.callproc(proc, [bookId, authorId])
                    cursor.stored_results()
                    conn.commit()
                    return 1
                
        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        return None
    
    def insertMorpheme(self, new_morpheme):
        if len(new_morpheme) != 2:
            return None
        
        proc = "morpheme_ins"
        get_morpheme = "Select * from Morpheme where value = %s;"
        try:
            while True:
                conn = connection.MySQLConnection(**self.config)
                cursor = conn.cursor()
                new_id = random.randint(0, MAX_ID)
                cursor.callproc(proc, [new_id, new_morpheme])
                conn.commit()
                cursor.close()
                
                cursor = conn.cursor(dictionary=True)
                cursor.execute(get_morpheme, [new_morpheme])
                results = cursor.fetchall()

                cursor.close()
                conn.close()

                if len(results) > 0:
                    return Morpheme(results[0]["value"], results[0]["MorphemeId"])
                
        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
def extractWords(pathName, bookId):
    words = []
    order = 0 
    with pymupdf.open(pathName) as doc:
        for page in doc:
            for word in page.get_text_words():
                words.append(BookWordOrder(word[4], order, bookId))
                order =+ 1
     
    return words

def wordToMorpheme(word):
    if len(word) % 2 == 1:
        word += "\0"
    return re.findall("..", word)    
    

def createAuthor(name):
    pass

def createBook(title):
    pass

def createToken(vocabId, bookId, order):
    pass

def main():
    print(extractWords("D:/des_books/A Gentle Introduction to ROS.pdf"))
            
        


if __name__ == "__main__":
    config_path = "C:/Users/russ2/Desktop/config.json"
    try:
        with open(config_path) as f:
            config = json.load(f)
            
            dal = textTokinzerDAL(config)
            print(dal.insertBook("tertedfdt"))
            #print(dal.insertAuthor("tertedfdt"))
            # print(dal.insertMorpheme("vc"))
    except Exception as e:
        print(e) 
        
    #main()
