from mysql.connector import (connection, errorcode, Error as mySQLError)
import random
import models

MAX_ID = 16581375

class TextTokenizerDAL:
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
    
    def insertToken(self, bookId, morphemeId, vocabId, order):
        if bookId < 1 or morphemeId < 1 or vocabId < 1:
            return None
        
        proc = "token_ins"

        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor() as cursor:
                    cursor.callproc(proc, [vocabId, morphemeId, bookId, order])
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
    
    def insertBookAuthorLink(self, authorId, bookId):
        if bookId < 1 or authorId < 1:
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
    
    def insertVocabulary(self, new_vocab) -> models.Vocabulary:
        if len(new_vocab) < 1:
            return None
        
        proc = "vocab_ins"
        get_vocab = "Select * from Vocabulary where value = %s;"
        try:
            while True:
                with connection.MySQLConnection(**self.config) as conn:
                    with conn.cursor() as cursor:
                        new_id = random.randint(0, MAX_ID)
                        cursor.callproc(proc, [new_id, new_vocab])
                        conn.commit()
                        cursor.close()
                        
                        cursor = conn.cursor(dictionary=True)
                        cursor.execute(get_vocab, [new_vocab])
                        results = cursor.fetchall()
                        if len(results) > 0:
                            return models.Vocabulary(results[0]["value"], results[0]["vocabularyId"])

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
        
    
    def insertMorpheme(self, new_morpheme) -> models.Morpheme:
        if len(new_morpheme) != 2:
            return None
        
        proc = "morpheme_ins"
        get_morpheme = "Select * from Morpheme where value = %s;"
        try:
            while True:
                with connection.MySQLConnection(**self.config) as conn:
                    with conn.cursor() as cursor:
                        new_id = random.randint(0, MAX_ID)
                        cursor.callproc(proc, [new_id, new_morpheme])
                        conn.commit()
                        cursor.close()
                        
                        cursor = conn.cursor(dictionary=True)
                        cursor.execute(get_morpheme, [new_morpheme])
                        results = cursor.fetchall()
                        if len(results) > 0:
                            return models.Morpheme(results[0]["value"], results[0]["MorphemeId"])

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
    def getVocabByID(self, vocabId):
        proc =  "vocab_by_id_sel"
        ret_item = []
        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.callproc(proc, [vocabId])
                    for result in cursor.stored_results():
                        records = result.fetchall()
                        for row in records:
                           ret_item.append(models.Vocabulary(row["value"], row["vocabularyId"]))
            
            return ret_item

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None

    def getAllVocabBook(self, vocabId):
        proc =  "vocab_id_by_book_sel"
        ret_item = []
        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.callproc(proc, [vocabId])
                    for result in cursor.stored_results():
                        records = result.fetchall()
                        for row in records:
                           ret_item.append(row["vocabId"])
            
            return ret_item

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
    def getAllWordBook(self, bookid):
        proc =  "words_books_sel"
        ret_item = []
        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.callproc(proc, [bookid])
                    for result in cursor.stored_results():
                        records = result.fetchall()
                        for row in records:
                           ret_item.append(row["value"])
            
            return ret_item

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
    def getTokensByBook(self, bookid):
        proc = "all_tokens_by_book_sel"
        ret_item = []
        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.callproc(proc, [bookid])
                    for result in cursor.stored_results():
                        records = result.fetchall()
                        for row in records:
                           ret_item.append(models.DbToken(row["tokenId"], row["wordOrder"], row["vocabId"], row["morphemeId"], row["bookId"]))
            
            return ret_item

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
    
    
    
    
class CacheDAL:
    def __init__(self, config):
        self.config = config
        
    def getAllMorphemes(self):
        proc = "all_morpheme_select"
        ret_item = []
        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.callproc(proc)
                    for result in cursor.stored_results():
                        records = result.fetchall()
                        for row in records:
                           ret_item.append(models.Morpheme(row["value"], row["MorphemeId"]))
            
            return ret_item

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
    def getAllVocabs(self):
        proc = "all_vocab_select"
        ret_item = []
        try:
            with connection.MySQLConnection(**self.config) as conn:
                with conn.cursor(dictionary=True) as cursor:
                    cursor.callproc(proc)
                    for result in cursor.stored_results():
                        records = result.fetchall()
                        for row in records:
                           ret_item.append(models.Vocabulary(row["value"], row["vocabularyId"]))
            
            return ret_item

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
    
    def insertVocabulary(self, new_vocab) -> models.Vocabulary:
        if len(new_vocab) < 1:
            return None
        
        proc = "vocab_ins"
        get_vocab = "Select * from Vocabulary where value = %s;"
        try:
            while True:
                with connection.MySQLConnection(**self.config) as conn:
                    with conn.cursor() as cursor:
                        new_id = random.randint(0, MAX_ID)
                        cursor.callproc(proc, [new_id, new_vocab])
                        conn.commit()
                        cursor.close()
                        
                        cursor = conn.cursor(dictionary=True)
                        cursor.execute(get_vocab, [new_vocab])
                        results = cursor.fetchall()
                        if len(results) > 0:
                            return models.Vocabulary(results[0]["value"], results[0]["vocabularyId"])

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None
        
    
    def insertMorpheme(self, new_morpheme) -> models.Morpheme:
        if len(new_morpheme) != 2:
            return None
        
        proc = "morpheme_ins"
        get_morpheme = "Select * from Morpheme where value = %s;"
        try:
            while True:
                with connection.MySQLConnection(**self.config) as conn:
                    with conn.cursor() as cursor:
                        new_id = random.randint(0, MAX_ID)
                        cursor.callproc(proc, [new_id, new_morpheme])
                        conn.commit()
                        cursor.close()
                        
                        cursor = conn.cursor(dictionary=True)
                        cursor.execute(get_morpheme, [new_morpheme])
                        results = cursor.fetchall()
                        if len(results) > 0:
                            return models.Morpheme(results[0]["value"], results[0]["MorphemeId"])

        except mySQLError as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                print("Something is wrong with your user name or password")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                print("Database does not exist")
            else:
                print(err)
        
        return None