CREATE DEFINER=`russ`@`%` PROCEDURE `vocab_by_id_sel`(
	in vocabid int
)
BEGIN
	select
		vocabularyId,
        value
	from Vocabulary
    where vocabularyId = vocabid;
END