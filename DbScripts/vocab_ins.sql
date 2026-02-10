CREATE DEFINER=`russ`@`%` PROCEDURE `vocab_ins`(
	In vocabularyId INT,
    IN v varchar(255)
)
BEGIN
	DECLARE EXIT HANDLER FOR SQLSTATE '23000'
    BEGIN
        SELECT vocabularyId, value from Vocabulary where value = v;
    END;
    
	insert into Vocabulary(vocabularyId, value)
    values(vocabularyId, v);
    
     SELECT vocabularyId from Vocabulary where value = v;
END