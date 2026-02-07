CREATE DEFINER=`russ`@`%` PROCEDURE `token_ins`(
	IN tokVal varchar(255),
    IN tokId INT,
    IN bookId INT
)
BEGIN
	insert into Token(tokVal, tokValId, bookId)
    values(tokVal, tokId, bookId);
END