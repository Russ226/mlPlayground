CREATE DEFINER=`russ`@`%` PROCEDURE `all_tokens_by_book_sel`(
	in bookid int
)
BEGIN

	select 
		tokenId,
        wordOrder,
        vocabId,
        morphemeId,
        bookId
	from Token
    where bookId = bookid;

END