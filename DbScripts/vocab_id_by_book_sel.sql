CREATE DEFINER=`russ`@`%` PROCEDURE `vocab_id_by_book_sel`(
	in bookid int
)
BEGIN
	select 
        vocabId
	from Token
    where bookId = bookid
    group by vocabId;
END