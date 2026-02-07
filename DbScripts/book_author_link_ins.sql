CREATE DEFINER=`russ`@`%` PROCEDURE `book_author_link_ins`(
	IN bookId int,
    IN authorId int
)
BEGIN
	insert into AuthorBookLink(bookId, authorId)
    values(bookId, authorId);
END