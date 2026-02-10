CREATE DEFINER=`russ`@`%` PROCEDURE `morpheme_ins`(
	IN morphemeid int,
    IN v varchar(2)
)
BEGIN

	DECLARE EXIT HANDLER FOR SQLSTATE '23000'
    BEGIN
        SELECT MorphemeId, value from Morpheme where value = v;
    END;
    
	insert into Morpheme(MorphemeId, value)
    values(morphemeid, v);
    
     SELECT * from Morpheme where value = v;
END