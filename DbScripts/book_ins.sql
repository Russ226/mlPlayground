CREATE DEFINER=`russ`@`%` PROCEDURE `book_ins`(
	IN bookName varchar(255)
)
BEGIN
	insert into Book(title)
    values(bookName);
    
    SELECT LAST_INSERT_ID() as bookId;
END