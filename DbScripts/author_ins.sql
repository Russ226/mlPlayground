CREATE DEFINER=`russ`@`%` PROCEDURE `author_ins`(
	IN authorName varchar(255)
)
BEGIN
	insert into Author(name)
    values(authorName);
    
    SELECT LAST_INSERT_ID() as authorId;
END