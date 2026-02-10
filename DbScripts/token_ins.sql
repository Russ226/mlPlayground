CREATE DEFINER=`russ`@`%` PROCEDURE `token_ins`(
	IN vocabId INT,
	IN morphemeId INT,
	IN bookId INT,
    IN wO INT
)
BEGIN
	insert into Token(vocabId, morphemeId, bookId, wordOrder)
    values(vocabId, morphemeId, bookId, wO);
END