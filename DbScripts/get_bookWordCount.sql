CREATE DEFINER=`russ`@`%` PROCEDURE `get_bookWordCount`(
	In bId int,
    IN vId int
)
BEGIN
	select 
	count(*) as wordCount
	from (
		select wordOrder, vocabId, bookId FROM Token 
			where bookId = bId and vocabId = vId group by wordOrder, vocabId, bookId
	) as bookVocabOrder;
END