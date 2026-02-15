CREATE DEFINER=`russ`@`%` PROCEDURE `all_vocab_select`()
BEGIN
	select vocabularyId, value from Vocabulary;
END