CREATE DEFINER=`russ`@`%` PROCEDURE `words_books_sel`(
	IN bookid int
)
BEGIN
	select
		t.vocabId,
		v.value
	from Token t
    join Vocabulary v ON v.vocabularyId = t.vocabId
    where t.bookId = bookid
    group by v.value, t.vocabId;
END